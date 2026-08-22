# Benchmark suite

Produces a real `(application, type of inefficiency, optimization, speedup)`
table -- the format requested against DrGPUM's own Table 4 -- from real
programs, not invented numbers.

## What's in it

Three baseline/optimized pairs, vendored in DrGPUM's own upstream source tree
(`profiler-enhanced/samples/`) and picked for being self-contained: each one
generates its own synthetic input, so there's no dataset to fetch first.

| Application | Type of inefficiency | What the optimized variant does differently |
|---|---|---|
| `streamcluster` | `REDUNDANT_H2D_COPY` | Gates each `cudaMemcpy` behind a dirty flag instead of re-sending unchanged buffers every iteration -- this is literally the finding kind our own `agent/drgpum/detectors.py` looks for. |
| `backprop` | Redundant zero-value device write | Skips a weight-update write when both operands are exactly zero. |
| `pathfinder` | Oversized allocation | `data`/`wall`/`result` are declared `int` though every value stored in them fits in a byte; the optimized variant uses `uint8_t`, cutting those allocations and transfers to 1/4 size. |

Every row's "what changed" claim is written from actually reading the source
diff (`diff -u profiler-enhanced/samples/X profiler-enhanced/samples/X-vp-opt`),
not inferred from a filename. huffman, bfs, hotspot, cfd, and hotspot3D also
have an optimized variant vendored, but were left out of this first pass:
huffman and bfs need an external input file that isn't in this repo, and
hotspot/srad_v1's diffs touch the actual numeric stencil in a way that needs
closer correctness review before trusting a comparison. Good next candidates,
not included yet.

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

1. **Build** both variants (`make` in each sample directory).
2. **Correctness** -- diff stdout between baseline and optimized. If a
   program prints nothing informative by default, this is reported as
   `unchecked`, not `pass` -- an absence of evidence isn't evidence.
   `unchecked` is a signal to read the diff yourself before trusting the
   speedup number, not an error.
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
