"""
REMOVED -- this module parsed a profile format that does not exist.

It read

    kernel_name,runtime_ms,sm_utilization_%,memory_bandwidth_%

and classified kernels MEMORY_BOUND / COMPUTE_BOUND / LAUNCH_OVERHEAD from
SM-utilisation and bandwidth thresholds. DrGPUM emits none of those fields and
records no timing or utilisation counters at all -- it is a memory profiler.
Every sample CSV that shipped alongside this module was synthetic, so nothing
downstream of it was ever measuring a real program.

The likely origin of the mistake: DrGPUM writes a file named
`memory_liveness.csv` which, despite the extension, contains lines like
`op_id: 214, ALLOC 1000` rather than columnar data.

Replaced by `agent/drgpum/`, whose formats are derived from the profiler source
(`redshow/src/analysis/memory_liveness.cpp`):

    from agent.drgpum import parse_profile, analyze, format_report

    profile  = parse_profile("drgpum_out/")     # the gvprof output DIRECTORY
    findings = analyze(profile)
    print(format_report(profile, findings))

or from the command line:

    python -m agent.drgpum drgpum_out/ --json findings.json

This shim exists so that anything still importing the old module fails with an
explanation instead of an ImportError. Delete it once nothing imports it.
"""

_MESSAGE = (
    "parse_drgpum_csv has been removed: it parsed a kernel-timing CSV schema "
    "that DrGPUM never produced. Use `agent.drgpum.parse_profile(<gvprof output "
    "directory>)` instead -- see agent/SKILL.md."
)


def __getattr__(name):
    raise NotImplementedError(f"{_MESSAGE} (requested: {name!r})")
