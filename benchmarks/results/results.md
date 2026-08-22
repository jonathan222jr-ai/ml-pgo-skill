# Benchmark results — 2026-08-22, RTX 3090

Real baseline/optimized program pairs, run via `benchmarks/run_suite.py`.
Correctness is a byte-for-byte diff of each program's actual result file
(`output.txt` / `result.txt`), not stdout — stdout on two of these programs
embeds wall-clock timing, which differs between two runs of the identical
binary and is not a valid correctness signal. (The first run of this suite
diffed stdout by mistake; see `run_suite.py`'s git history and
`runs/ledger.jsonl` iterations 1 and 3 for that mistake and its correction.)

| Application | Type of inefficiency | Optimization | Correctness | Speedup | Peak memory |
|---|---|---|---|---|---|
| streamcluster | `REDUNDANT_H2D_COPY` (matches this project's own detector kind) | Gate each `cudaMemcpy` behind a dirty flag instead of re-sending unchanged buffers every iteration | **pass** (output.txt byte-identical) | 1.00x — copy time is a small fraction of a ~3.3s run dominated by CPU-side clustering | 69.6 MB → 69.6 MB (0.0%) — expected; this saves transfer time, not footprint |
| backprop | Redundant zero-value device write (value-pattern) | Skip a weight-update write when both operands are exactly zero | **pass**, weaker signal — stdout structural match only, weights not diffed | **1.46x** (259.3 ms → 177.6 ms, median of 5) | 9.0 MB → 9.0 MB (0.0%) — expected, compute-side fix |
| pathfinder | Oversized allocation (`int` where `uint8_t` "should" suffice) | Narrow `data`/`wall`/`result` from 4-byte `int` to `uint8_t` | **FAIL** — 64/10.2M output values wrong, consistent with `uint8_t` (mod 256) overflow in the 20-step DP accumulation | not reported | not reported (would have been 38.5 MB → 9.6 MB / 75.0% had it been correct — explicitly not claimed) |
| lavaMD | Oversized allocation (`FOUR_VECTOR`/`fp` where `FOUR_INT`/`int8_t` "should" suffice, for particle distance + charge) | Narrow both the per-particle distance and charge arrays to `int8_t` | **FAIL** — all 100,000 particle force vectors differ, consistently ~50x smaller, same sign | not reported | not reported (would have been 7.5 MB → 4.2 MB / 44.6% had it been correct — explicitly not claimed) |

## Why pathfinder and lavaMD matter more than the passing rows

These are the results the correctness gate exists to produce. Both looked
reasonable by inspection before running:

- **pathfinder** — every *seed* value is `0-9`, well inside a `uint8_t`. But
  the kernel accumulates costs over 20 pyramid steps, and those partial sums
  exceed 255 by the end. Real overflow bug, not a benign simplification.
- **lavaMD** — the distance array's narrowing is internally consistent (host
  drops its `/10.0`, kernel adds an equivalent `/10.0` back on read). The
  charge array's narrowing is not: the kernel was updated to divide by `10.0`
  on read, but the host-side generator for charge was never updated to match
  — it still produces a fraction in `[0.1, 1.0]` and stores it into an
  `int8_t`, which truncates under C's normal float-to-int conversion rules.
  Most charges become exactly 0; only the `rand()%10==9` case (charge exactly
  `1.0`) survives as `1`. A sparse, ~50x-attenuated charge field, not a
  uniform zero — visible in the result diff as a consistent scale factor
  rather than an all-zero output.

Both would have shipped a real-looking memory-reduction number (75% and
44.6% respectively) with a wrong answer, if this suite had not diffed the
actual output file instead of trusting a plausible-looking source diff.

## Full data

`results.json` in this directory; `runs/ledger.jsonl` on the machine that ran
this (currently the remote GPU box, not this checkout) has all 7 iterations,
including the three superseded by fixes to the harness itself (a stdout-based
correctness check biased by embedded timing, and a build that silently
dropped `OUTPUT=1` against a stale object file).
