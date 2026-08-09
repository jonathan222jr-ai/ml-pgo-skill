---
name: drgpum-memory-pgo
description: Find, quantify, and fix GPU memory inefficiencies in CUDA/PyTorch applications using DrGPUM memory_liveness profiles. Use when the user has a DrGPUM output directory, wants to reduce peak GPU memory, is hitting CUDA out-of-memory, or wants to raise batch size on fixed hardware. Not for kernel timing, SM occupancy, or instruction-level tuning -- DrGPUM records no timing counters; use Nsight Compute for those.
---

# DrGPUM Memory-PGO

Profile-guided optimization for **GPU memory**, not GPU time.

DrGPUM answers one question well: *which bytes are resident on the device
without earning their place there?* Every workflow below is built on that and
nothing else. If a question is about how fast a kernel runs, this skill is the
wrong tool — say so and stop.

## What DrGPUM actually produces

Run:

```bash
gvprof -v -e memory_liveness ./your_app
```

Output is a **directory of plain-text files**, not a CSV table:

| File | Contents |
|---|---|
| `memory_liveness.txt` | per-object op list: `[<object_id>]: <op_id>(<op_enum>), ...` |
| `memory_size_list.txt` | `op_id=<object_id>, size=<bytes>`, size-descending |
| `kernel_list.txt` | `<op_id>, <ctx_id>` — one line per kernel launch |
| `memory_liveness.csv` | **not CSV.** Peak summary + `op_id: <n>, ALLOC <ctx>` trace |
| `memory_growth_sequence.txt` | peak summary + running-total timeline |
| `operation_stream_info.txt` | the trace again, annotated with CUDA stream ids |

Op enum (`redshow/include/analysis/memory_liveness.h:110`):
`0 ALLOC · 1 SET · 2 COPYT (H2D) · 3 COPYF (D2H) · 4 ACCESS · 5 FREE · 6 SUBALLOC · 7 SUBFREE`

The peak summary carried in two of those files is the headline:

```
memory_peak_kernel: 214
optimal_memory_peak: 402653184 B
current_memory_peak: 1140850688 B
```

**`current − optimal` is the recoverable memory.** It bounds everything this
skill can achieve on a given run.

### Two things DrGPUM does not have

- **No timing.** No `runtime_ms`, no SM utilisation, no bandwidth percentage.
  Any analysis quoting those numbers from a DrGPUM run is fabricated.
- **No wall clock at all.** `op_id` orders events but its magnitude is
  meaningless. Kernel-launch count is the only usable clock, which is why idle
  spans here are measured in kernel launches.

## Workflow

### Step 1 — Parse and rank. Never skip.

```bash
python -m agent.drgpum <profile_dir> --json findings.json
```

Read `findings.json`. Do not form a hypothesis before reading it. Each finding
already carries `evidence` / `harm` / `fix`.

### Step 2 — Pick one finding

Take the highest-severity finding that is **live at `memory_peak_kernel`**.
Only allocations resident at the peak can lower the peak; fixing a large
DELAYED_FREE that lives entirely after the high-water mark changes nothing.

Fix exactly one finding per iteration. Batching changes makes the re-profile
uninterpretable.

### Step 3 — Locate it in source

Findings identify a DrGPUM object id, not a line of code. To bridge that gap,
in order of reliability:

1. **`memory_liveness.csv.context`** — the call path for every context id:

   ```
   95  Malloc  1 count(s)
   Unknown:0	main#
   Unknown:0	cudaMalloc#
   ```

   `Profile.call_stack_for(obj)` joins this automatically: object → alloc op_id
   → context id → call stack. This is the primary method and needs no special
   build flags.
2. `torch_python_states.txt` / `torch_libunwind_backtrace.txt` if the build has
   `REDSHOW_TORCH_SUBMEMORY_ANALYSIS` enabled — these add Python-level frames.
3. Match the object's `size_bytes` against tensor shapes × dtype in the model.
4. Correlate the alloc op_id against `kernel_list.txt` ordering to find which
   phase of the program allocated it.

State which of these you used. If none of them identifies the site,
**say the object is unlocated and stop** — do not guess at a tensor.

### Step 4 — Apply the fix

| Finding | Fix |
|---|---|
| `NEVER_USED` | Delete the allocation outright |
| `LATE_FIRST_USE` | Sink the allocation to first use; construct lazily |
| `DELAYED_FREE` | `del` at last use; narrow scope; drop stale references |
| `NEVER_FREED` | Explicit free; check for tensors accumulating in a list across iterations (store `.detach()` / `.item()`) |
| `REDUNDANT_H2D_COPY` | Hoist loop-invariant transfers; pinned memory + `non_blocking=True` |
| `PEAK_MEMORY_GAP` | Not directly actionable — it's the budget the others draw down |

### Step 5 — Verify correctness before performance

Run the application's own tests, or compare output tensors against the
pre-change run within tolerance. **A memory reduction that changes results is
not an optimization.** If correctness fails, revert and mark the finding
`rejected: breaks correctness`.

### Step 6 — Re-profile and compare

```bash
gvprof -v -e memory_liveness ./your_app     # into a new directory
python -m agent.drgpum <new_dir> --json after.json
```

Report the delta in `current_memory_peak`. That number, measured the same way
before and after, is the result.

## Termination clauses

Stop and report. Do not continue iterating when any of these holds:

1. **Peak reduction < 2%** on the last iteration — below run-to-run noise.
2. **`current_memory_peak` within 10% of `optimal_memory_peak`** — the
   remaining gap is allocator behaviour, not program structure.
3. **Three consecutive iterations with no accepted fix.**
4. **Correctness check fails twice** on the same finding — the finding is
   wrong about the object's lifetime; record why and move on.
5. **No finding above severity 1%** remains.
6. **The object cannot be located in source** (Step 3) — report it as an
   unlocated finding rather than editing speculatively.

Hitting a termination clause is a successful outcome and gets reported as one.

## Memory (what to carry between iterations)

**Ledger — append only, never edit.** One line per iteration:
`iteration, finding kind, object id, action taken, peak before, peak after, correctness pass/fail`.
This is the experimental record. It is what the writeup is built from.

**View — recompute, never trust a stale copy.** Parsed profiles and rankings.
Re-derive from the profile directory each iteration; a profile from two fixes
ago describes a program that no longer exists.

**Policy — the accumulating lesson.** Which fix kinds worked on this codebase,
which allocation sites resisted, which findings were false positives and why.
Consult this before Step 2 to avoid re-attempting a known dead end.

Do not re-read the whole conversation to answer "what did we already try" —
read the ledger.

## Reporting a finding

Every reported inefficiency must answer three questions, in this order. A
finding missing any of them is not ready to report:

1. **What** — object id, size, and the op sequence proving the claim.
2. **Why harmful** — bytes × kernel launches idle, and what that costs
   concretely (peak memory, achievable batch size, OOM risk).
3. **How fixed** — the source change made, plus the measured before/after peak.

## Common failure modes

- **Treating `memory_liveness.csv` as CSV.** It is a text trace. Parsing it as
  columns is what produced the fictional kernel-timing schema this skill
  replaced.
- **Reporting a peak drop without a correctness check.** Freeing memory the
  program still needed shows a beautiful profile and wrong answers.
- **Optimizing objects not live at the peak.** Real reduction, zero effect on
  the number that matters.
- **Fixing several findings at once.** The re-profile then attributes nothing.
- **Comparing runs with different batch sizes or input data.** Only compare
  profiles captured with identical workload configuration.

## Reference

- Mao Lin, Keren Zhou, Pengfei Su. *DrGPUM: Guiding Memory Optimization for
  GPU-accelerated Applications.* ASPLOS '23. https://doi.org/10.1145/3582016.3582044
- Parser and detector implementation: `agent/drgpum/`
- Format derivation: `redshow/src/analysis/memory_liveness.cpp`, `output_*` functions
