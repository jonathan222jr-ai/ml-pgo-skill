---
name: drg-profile-analyzer
description: Parse and rank memory inefficiencies in a DrGPUM memory_liveness profile directory. Use when the user has run `gvprof -e memory_liveness` and needs to know what is wrong and how much it costs. Not for kernel timing or occupancy analysis -- DrGPUM measures memory, not time.
---

# Stage 1: DrGPUM Profile Analyzer

**Input:** the output *directory* from `gvprof -v -e memory_liveness ./app`.
Not a CSV. See `agent/SKILL.md` for the file formats.

## Run it

```bash
python -m agent.drgpum <profile_dir> --json findings.json
```

Detection is deterministic and runs locally. Read `findings.json` before
forming any hypothesis.

## What it reports

Whole-run:

- `current_memory_peak` vs `optimal_memory_peak`, and the gap between them
- `memory_peak_kernel` -- which kernel launch the high-water mark occurred at
- object count and kernel-launch count

Per object:

| Kind | Condition |
|---|---|
| `NEVER_USED` | ALLOC with no ACCESS, SET, COPYT, or COPYF ever |
| `LATE_FIRST_USE` | long gap between ALLOC and first use |
| `DELAYED_FREE` | long gap between last use and FREE |
| `NEVER_FREED` | ALLOC with no matching FREE |
| `REDUNDANT_H2D_COPY` | COPYT overwritten by COPYT with no read between |

An object can carry several kinds at once -- that is normal, not a bug. Rank by
`severity`, do not deduplicate.

## Ranking

`severity` is idle byte-kernels as a share of (peak bytes x kernel launches).
Because DrGPUM emits no timestamps, kernel-launch count is the clock.

Thresholds default to 64 KB and 8 kernel launches; lower them with
`--min-bytes` / `--min-idle-kernels` if a run reports nothing.

## Golden rule

**Only allocations live at `memory_peak_kernel` can reduce peak memory.** A
large `DELAYED_FREE` that lives entirely after the high-water mark is real
waste but will not move the headline number. Check this before recommending it.

## Do not

- Report kernel runtime, SM utilization, or memory bandwidth. DrGPUM records
  none of them.
- Parse `memory_liveness.csv` as columnar data -- it is a text op-trace.
- Compare profiles captured with different batch sizes or input data.

Next: `optimization-suggester`.
