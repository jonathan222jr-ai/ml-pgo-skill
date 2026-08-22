#!/usr/bin/env python3
"""
Real baseline-vs-optimized benchmark suite, for the (application, type of
inefficiency, optimization, speedup) table the paper's Table 4 reports.

This does NOT invent numbers. It builds real programs, times real runs,
diffs real output for correctness, and profiles real memory under DrGPUM.
If a step can't run here (no nvcc, no GPU, no DrGPUM toolchain), it says so
and moves on -- it never fills in a result it didn't measure.

Requires: the remote GPU machine, with nvcc on PATH, and (for the memory
step) the DrGPUM toolchain sourced -- see README.md "Building the profiler".
Takes zero GPU-side setup beyond that: all three programs below generate
their own synthetic input, so there is no dataset to fetch first.

    python benchmarks/run_suite.py                # everything
    python benchmarks/run_suite.py --skip-profile  # timing + correctness only
    python benchmarks/run_suite.py --only streamcluster
    python benchmarks/run_suite.py --runs 9        # more timing samples

Writes benchmarks/results/results.json and results.md. Also appends one
Ledger entry per benchmark (runs/ledger.jsonl) so `python main.py ledger`
shows these alongside any other optimization iterations.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.drgpum import analyze, human_bytes, parse_profile  # noqa: E402
from agent.helpers.benchmark_runner import ProfilerNotFound, profile  # noqa: E402
from agent.ledger import Ledger  # noqa: E402

SAMPLES = ROOT / "profiler-enhanced" / "samples"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class Benchmark:
    name: str
    baseline_dir: str          # relative to SAMPLES
    optimized_dir: str         # relative to SAMPLES
    binary: str                # built binary name, same in both dirs
    args: List[str]            # run arguments (no external data files)
    inefficiency: str          # what the diff actually does -- written by
    #                            hand from reading the source diff, not
    #                            inferred, since this is a claim about intent
    diff_summary: str
    output_file: Optional[str] = None  # deterministic result file, relative
    #   to the run dir, to diff for correctness instead of stdout. Several of
    #   these programs print wall-clock timing to stdout (which legitimately
    #   differs run to run even for two runs of the *same* binary) but write
    #   their actual computed result to a file -- diffing stdout there is not
    #   a correctness check, it is a coin flip. Set this whenever the source
    #   confirms such a file exists (grep for `fopen`/`FILE *fp`).
    make_args: List[str] = field(default_factory=list)  # extra `make VAR=val`
    #   arguments, for a Makefile that gates real output behind a flag (e.g.
    #   lavaMD's result.txt write is `#ifdef OUTPUT`, compiled in only with
    #   `make OUTPUT=1` -- without it the binary runs fine, exits 0, and
    #   silently never writes the file the correctness check needs).


BENCHMARKS = [
    Benchmark(
        name="streamcluster",
        baseline_dir="streamcluster",
        optimized_dir="streamcluster-vp-opt",
        binary="sc_gpu",
        args=["10", "20", "256", "65536", "65536", "1000", "none", "output.txt", "1"],
        inefficiency="REDUNDANT_H2D_COPY",
        diff_summary=(
            "Re-sends center_table / points / switch_membership to the device "
            "every iteration even when unchanged since the last transfer. The "
            "optimized version gates each cudaMemcpy behind a dirty flag."
        ),
        output_file="output.txt",  # the 8th run arg; stdout also prints
        #   wall-clock timing (e.g. "time = 3.42s") that differs run to run
        #   regardless of correctness -- diff output.txt, never stdout, here.
    ),
    Benchmark(
        name="backprop",
        baseline_dir="backprop",
        optimized_dir="backprop-vp-opt",
        binary="backprop",
        args=["65536"],
        inefficiency="REDUNDANT_ZERO_WRITE (value-pattern)",
        diff_summary=(
            "Writes a weight update unconditionally even when both the delta "
            "and the old weight are exactly zero. The optimized version skips "
            "the write (and the read-modify-write it implies) in that case."
        ),
        # No output file: this program only ever prints log lines (input
        # size, "Training done", ...), never the trained weights themselves,
        # unless a save path is passed on the command line (it isn't here).
        # A stdout match is a real signal -- both runs completed the same
        # steps without error -- but it does NOT verify the computed weights
        # are numerically identical. Weaker evidence than the other two rows;
        # said so wherever this result is reported.
    ),
    Benchmark(
        name="pathfinder",
        baseline_dir="pathfinder",
        optimized_dir="pathfinder-vp-opt",
        binary="pathfinder",
        args=["100000", "100", "20"],
        inefficiency="OVERSIZED_ALLOCATION (int where uint8_t suffices)",
        diff_summary=(
            "data/wall/result are 4-byte int, though every value stored in "
            "them is a small non-negative integer. The optimized version uses "
            "uint8_t, cutting the allocation and every cudaMemcpy for these "
            "arrays to 1/4 size."
        ),
        output_file="result.txt",  # written by the BENCH_PRINT block via
        #   `FILE *fp = fopen("result.txt", "w")`; nothing is ever printed to
        #   stdout (fp is not stdout), so a stdout diff here always compares
        #   two empty strings and proves nothing either way.
    ),
    Benchmark(
        name="lavaMD",
        baseline_dir="lavaMD",
        optimized_dir="lavaMD-vp-opt",
        binary="lavaMD",
        args=["-boxes1d", "10"],
        inefficiency="OVERSIZED_ALLOCATION (FOUR_VECTOR/fp -> FOUR_INT/int8_t for particle distance+charge)",
        diff_summary=(
            "rv (distance) goes from FOUR_VECTOR (4 doubles) to FOUR_INT (4 "
            "int8_t): host now stores rand()%10+1 as a raw small int instead "
            "of dividing by 10.0 first, and the kernel divides by 10.0 on the "
            "way into shared memory instead -- same host RNG draws, so this "
            "part looks numerically equivalent. qv (charge) also narrows to "
            "int8_t and the kernel was updated to divide by 10.0 on read, but "
            "main.c's host-side generator for qv (line ~242) still computes "
            "(rand()%10+1)/10.0 -- a fraction in [0.1, 1.0] -- and stores it "
            "into an int8_t, which truncates to exactly 0 for every particle. "
            "Read from the source; not yet run. If that reading is right, "
            "every charge becomes 0 in the optimized variant and the "
            "correctness check below should fail for that reason specifically "
            "-- worth confirming empirically rather than trusting the diff."
        ),
        output_file="result.txt",  # `FILE *fptr = fopen("result.txt", "w")`
        #   in main.c, writing the final force vector (fv_cpu) per particle --
        #   fv_cpu's type is unchanged (still FOUR_VECTOR) in both variants,
        #   so this is a clean apples-to-apples diff target.
        make_args=["OUTPUT=1"],  # the fopen/fprintf block above is
        #   `#ifdef OUTPUT` -- without this the binary builds, runs, exits 0,
        #   and never writes result.txt at all.
    ),
]


def sh(cmd: List[str], cwd: Path, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
    )


def cuda_lib_dirs() -> List[str]:
    """Best-effort CUDA library directories, derived from nvcc's own location
    rather than a hardcoded version -- this machine has multiple CUDA
    installs side by side, and `nvcc` on PATH is whichever one is active.
    Needed because some of these Makefiles link their final binary with
    plain gcc/g++, not nvcc, and gcc does not know CUDA's install layout
    the way nvcc does -- gcc's default search path doesn't reach it, so
    `-lcudart` fails to link even though nvcc itself works fine.
    """
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return []
    cuda_root = Path(nvcc).resolve().parent.parent
    candidates = [
        cuda_root / "targets" / "x86_64-linux" / "lib",
        cuda_root / "targets" / "x86_64-linux" / "lib" / "stubs",
        cuda_root / "lib64",
    ]
    return [str(p) for p in candidates if p.is_dir()]


def build(dir_: Path, make_args: Optional[List[str]] = None) -> Optional[str]:
    """Return an error string, or None on success.

    Always `make clean` first. Plain `make` only looks at file timestamps,
    not compiler flags -- a stale .o built without e.g. `OUTPUT=1` looks
    up to date against an unchanged .c and will not be recompiled just
    because this call asks for a different flag, silently reusing the old
    object file. Rebuilding a small sample program from scratch is cheap;
    a build that quietly ignores make_args is not.
    """
    env = os.environ.copy()
    lib_dirs = cuda_lib_dirs()
    if lib_dirs:
        existing = env.get("LIBRARY_PATH", "")
        env["LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([existing] if existing else []))
    subprocess.run(["make", "clean"], cwd=dir_, capture_output=True, text=True, timeout=60, env=env)
    r = subprocess.run(
        ["make", *(make_args or [])], cwd=dir_, capture_output=True, text=True, timeout=300, env=env
    )
    if r.returncode != 0:
        return f"make failed (exit {r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return None


def run_once(dir_: Path, binary: str, args: List[str]) -> subprocess.CompletedProcess:
    return sh([str(dir_ / binary), *args], cwd=dir_, timeout=120)


def check_correctness(
    baseline_dir: Path, optimized_dir: Path, binary: str, args: List[str],
    output_file: Optional[str] = None,
) -> str:
    """'pass' | 'fail' | 'unchecked'.

    Diffs `output_file` (the program's actual computed result) when one is
    given -- never stdout for these programs, several of which print
    wall-clock timing that legitimately differs between two runs of the
    *identical* binary. A stdout diff on timing-laden output isn't a
    correctness check, it's a coin flip that happens to look like one.
    Falls back to a stdout diff only when no output file is configured, and
    says 'unchecked' rather than guessing if that stdout is empty on both.
    """
    b = run_once(baseline_dir, binary, args)
    o = run_once(optimized_dir, binary, args)
    if b.returncode != 0 or o.returncode != 0:
        return "fail"

    if output_file:
        b_path, o_path = baseline_dir / output_file, optimized_dir / output_file
        if not b_path.is_file() or not o_path.is_file():
            return "unchecked"
        return "pass" if b_path.read_bytes() == o_path.read_bytes() else "fail"

    b_out, o_out = b.stdout.strip(), o.stdout.strip()
    if not b_out and not o_out:
        return "unchecked"
    return "pass" if b_out == o_out else "fail"


def time_median(dir_: Path, binary: str, args: List[str], runs: int) -> Optional[float]:
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = run_once(dir_, binary, args)
        if r.returncode != 0:
            return None
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def profile_peak(dir_: Path, binary: str, args: List[str], label: str) -> Optional[int]:
    binpath = str((dir_ / binary).resolve())
    try:
        out = profile([binpath, *args], label=label, runs_dir=str(RESULTS_DIR / "runs"))
    except (ProfilerNotFound, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"    memory profiling skipped: {e}")
        return None
    p = parse_profile(out)
    return p.current_memory_peak


def run_one(bm: Benchmark, args) -> dict:
    print(f"\n=== {bm.name} ===")
    base_dir = SAMPLES / bm.baseline_dir
    opt_dir = SAMPLES / bm.optimized_dir
    result = {
        "application": bm.name,
        "type_of_inefficiency": bm.inefficiency,
        "diff_summary": bm.diff_summary,
        "correctness": "unchecked",
        "speedup": None,
        "peak_before": None,
        "peak_after": None,
        "peak_reduction_pct": None,
        "error": None,
    }

    for label, d in (("baseline", base_dir), ("optimized", opt_dir)):
        print(f"  building {label} ({d})...")
        err = build(d, bm.make_args)
        if err:
            result["error"] = f"build failed for {label}: {err}"
            print(f"    FAILED: {err[:300]}")
            return result

    print("  checking correctness (stdout diff)...")
    result["correctness"] = check_correctness(base_dir, opt_dir, bm.binary, bm.args, bm.output_file)
    print(f"    correctness: {result['correctness']}")
    if result["correctness"] == "fail":
        print("    stopping here -- an optimization that changes output is not an optimization.")
        return result

    if not args.skip_timing:
        print(f"  timing ({args.runs} runs each)...")
        t_base = time_median(base_dir, bm.binary, bm.args, args.runs)
        t_opt = time_median(opt_dir, bm.binary, bm.args, args.runs)
        if t_base and t_opt:
            result["speedup"] = t_base / t_opt
            print(f"    baseline {t_base*1000:.1f} ms, optimized {t_opt*1000:.1f} ms -> {result['speedup']:.2f}x")
        else:
            print("    timing run failed; leaving speedup unmeasured")

    if not args.skip_profile:
        print("  profiling under DrGPUM (needs GPU + toolchain on PATH)...")
        peak_b = profile_peak(base_dir, bm.binary, bm.args, f"{bm.name}-baseline")
        peak_o = profile_peak(opt_dir, bm.binary, bm.args, f"{bm.name}-optimized")
        result["peak_before"], result["peak_after"] = peak_b, peak_o
        if peak_b and peak_o:
            result["peak_reduction_pct"] = (peak_b - peak_o) / peak_b * 100
            print(f"    peak {human_bytes(peak_b)} -> {human_bytes(peak_o)} "
                  f"({result['peak_reduction_pct']:.1f}%)")

    return result


def record_ledger(bm: Benchmark, result: dict) -> None:
    led = Ledger(str(ROOT / "runs" / "ledger.jsonl"))
    note = f"benchmark suite: application={bm.name}"
    if result.get("speedup"):
        note += f"; wall-clock speedup={result['speedup']:.2f}x"
    if result.get("peak_reduction_pct") is not None:
        note += f"; peak memory reduction={result['peak_reduction_pct']:.1f}%"
    led.record(
        kind=bm.inefficiency,
        action=bm.diff_summary[:80],
        correctness=result["correctness"] if result["correctness"] in ("pass", "fail", "unchecked") else "unchecked",
        peak_before=result.get("peak_before"),
        peak_after=result.get("peak_after"),
        note=note,
    )


def write_report(results: List[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "| Application | Type of inefficiency | Optimization | Speedup | Peak memory |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        speedup = f"{r['speedup']:.2f}x" if r.get("speedup") else "not measured"
        if r.get("peak_reduction_pct") is not None:
            peak = f"{human_bytes(r['peak_before'])} -> {human_bytes(r['peak_after'])} ({r['peak_reduction_pct']:.1f}%)"
        else:
            peak = "not measured"
        correctness_flag = "" if r["correctness"] == "pass" else f"  [!] correctness: {r['correctness']}"
        lines.append(
            f"| {r['application']} | {r['type_of_inefficiency']} | "
            f"{r['diff_summary'][:60]}... | {speedup}{correctness_flag} | {peak} |"
        )
    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {RESULTS_DIR / 'results.json'} and {RESULTS_DIR / 'results.md'}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", help="run a single benchmark by name")
    p.add_argument("--runs", type=int, default=5, help="timing samples per variant")
    p.add_argument("--skip-profile", action="store_true", help="skip the DrGPUM memory step")
    p.add_argument("--skip-timing", action="store_true", help="skip wall-clock timing")
    p.add_argument("--no-ledger", action="store_true", help="don't append to runs/ledger.jsonl")
    args = p.parse_args(argv)

    benchmarks = [b for b in BENCHMARKS if not args.only or b.name == args.only]
    if not benchmarks:
        print(f"no benchmark named {args.only!r}; choices: {[b.name for b in BENCHMARKS]}")
        return 2

    results = []
    for bm in benchmarks:
        r = run_one(bm, args)
        results.append(r)
        if not args.no_ledger and not r.get("error"):
            record_ledger(bm, r)

    write_report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
