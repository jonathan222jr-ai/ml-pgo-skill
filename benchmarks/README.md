# Benchmark suite

Produces a real `(application, type of inefficiency, optimization, speedup)`
table -- the format requested against DrGPUM's own Table 4 -- from real
programs, not invented numbers.

## What's in it

Four baseline/optimized pairs, vendored in DrGPUM's own upstream source tree
(`profiler-enhanced/samples/`) and picked for being self-contained: each one
generates its own synthetic input, so there's no dataset to fetch first.

| Application | Type of inefficiency | What the optimized variant does differently | Result (2026-08-22, RTX 3090) |
|---|---|---|---|
| `streamcluster` | `REDUNDANT_H2D_COPY` | Gates each `cudaMemcpy` behind a dirty flag instead of re-sending unchanged buffers every iteration -- this is literally the finding kind our own `agent/drgpum/detectors.py` looks for. | **pass**, 1.00x (copy time is a small fraction of a ~3.3s CPU-bound run), peak memory unchanged |
| `backprop` | Redundant zero-value device write | Skips a weight-update write when both operands are exactly zero. | **pass** (weaker signal, stdout only), **1.46x**, peak memory unchanged |
| `pathfinder` | Oversized allocation | `data`/`wall`/`result` narrowed from `int` to `uint8_t`. | **FAIL** -- overflow in the DP cost accumulation |
| `lavaMD` | Oversized allocation | Particle distance + charge narrowed from `FOUR_VECTOR`/`fp` to `FOUR_INT`/`int8_t`. | **FAIL** -- charge generator wasn't updated to match, truncates to ~0 |

Every row's "what changed" claim is written from actually reading the source
diff (`diff -u profiler-enhanced/samples/X profiler-enhanced/samples/X-vp-opt`),
not inferred from a filename. Full explanation of both failures, including the
result-file diffs that pin down the root cause, is in `results/results.md`.

**Half of these type-narrowing optimizations were broken.** That's the
headline finding of this suite, not a footnote: pathfinder and lavaMD both
look correct by inspection (every *seed* value fits the smaller type) and
both are wrong for a reason invisible without running the correctness check --
an accumulator that grows past the smaller type's range, and a second array
whose generator was never updated to match its new type. The two "skip
redundant work" optimizations (streamcluster, backprop) had no such trap and
both passed. This is exactly why `run_suite.py` diffs actual output before
reporting anything.

huffman, bfs, hotspot, cfd, hotspot3D, and srad_v1 also have an optimized
variant vendored, but aren't included yet: huffman and bfs need an external
input file that isn't in this repo, and hotspot/srad_v1's diffs touch the
actual numeric stencil closely enough to warrant the same scrutiny lavaMD
just got before trusting a comparison.

## Running it

Needs the remote GPU machine, `nvcc` on PATH, and (only for the memory step)
the DrGPUM toolchain sourced per the main README's "Building the profiler".

```bash
cd ml-pgo-skill
python benchmarks/run_suite.py
```

Useful flags:

```bash
python benchmarks/run_suite.py --only streamcluster   # just one
python benchmarks/run_suite.py --skip-profile          # timing + correctness only, no DrGPUM needed
python benchmarks/run_suite.py --runs 9                 # more timing samples (default 5, median taken)
```

Each benchmark runs through four gates, in order, and stops at the first one
that fails rather than reporting a partial result as if it were complete:

1. **Build** (`make clean && make`, plus any `Benchmark.make_args` -- e.g.
   lavaMD needs `OUTPUT=1` to compile in its result-file write at all; always
   cleaning first means a flag change actually takes effect instead of make
   silently reusing a stale object file built without it). CUDA's library
   directory is derived from `nvcc`'s own resolved path and added to
   `LIBRARY_PATH` for the build -- needed because a couple of these Makefiles
   link their final binary with plain `gcc`, not `nvcc`, and gcc doesn't know
   CUDA's install layout the way nvcc does.
2. **Correctness** -- diffs each program's actual result file
   (`Benchmark.output_file`, e.g. `output.txt` / `result.txt`) byte-for-byte,
   never stdout. Several of these programs print wall-clock timing to
   stdout, which legitimately differs between two runs of the *identical*
   binary -- diffing that isn't a correctness check, it's a coin flip that
   happened to look like one the first time this suite ran (see git history:
   the first run reported a false FAIL on streamcluster and a false
   `unchecked` on pathfinder this way, before the fix). Falls back to a
   stdout diff only when no output file is configured for that benchmark,
   and reports `unchecked` rather than guessing if that stdout is empty on
   both sides.
3. **Timing** -- median wall-clock time over `--runs` unprofiled executions
   of each variant. This is a real, if noisy, speedup measurement --
   *unrelated* to DrGPUM, which reports no timing data at all (see the main
   README).
4. **Memory** -- profiles both variants with `agent.helpers.benchmark_runner.profile()`
   (same code path `main.py profile` uses) and compares peak memory. Skipped
   automatically, with a printed reason, if the DrGPUM toolchain isn't on
   PATH -- the script still finishes and reports the numbers it does have.

## Output

- `benchmarks/results/results.md` -- the table, ready to paste into the
  progress report or slide deck.
- `benchmarks/results/results.json` -- the same data, structured.
- `benchmarks/results/runs/` -- raw DrGPUM captures per variant, same layout
  `main.py profile` produces.
- One `Ledger` entry per benchmark, appended to `runs/ledger.jsonl` (disable
  with `--no-ledger`). `python main.py ledger` will show these alongside any
  other optimization iterations on the project's own workload.

A benchmark whose correctness check fails is still recorded -- with
`correctness=fail` and no speedup reported -- because a rejected attempt is a
result too (see `agent/ledger.py`'s docstring). It is never silently dropped
or retried into a number that looks better.
