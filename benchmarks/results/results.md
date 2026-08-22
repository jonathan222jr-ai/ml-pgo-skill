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

## Why pathfinder matters more than the other two rows

This is the result the correctness gate exists to produce. The optimization
looks reasonable by inspection — every *seed* value is `0-9`, well inside a
`uint8_t` — but the pathfinder kernel accumulates costs over 20 pyramid
steps, and those partial sums exceed 255 by the end. The type narrowing is a
real bug, not a benign simplification, and it would have shipped a 75%
memory-reduction claim with a wrong answer if this run had not diffed the
actual output.

## Full data

`results.json` in this directory; `runs/ledger.jsonl` on the machine that ran
this (currently the remote GPU box, not this checkout) has all 5 iterations
including the two the fixed correctness check superseded.
