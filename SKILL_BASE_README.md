# ML-PGO with DrGPUM: GPU Optimization with Agent Skills

**End-to-end GPU kernel optimization using LLM agents and DrGPUM profiling.**

## What You Have

Three specialized agent skills for GPU optimization:

1. **SKILL 1: drg-profile-analyzer** (`agent-skills/drg-profile-analyzer/SKILL.md`)
   - Parse DrGPUM profiling output
   - Identify bottlenecks
   - Classify bottleneck type (memory-bound, compute-bound, launch-overhead, I/O-bound)

2. **SKILL 2: optimization-suggester** (`agent-skills/optimization-suggester/SKILL.md`)
   - Recommend specific optimizations
   - Rank by priority (impact/effort)
   - Provide before/after code examples

3. **SKILL 3: benchmark-validator** (`agent-skills/benchmark-validator/SKILL.md`)
   - Validate correctness of optimizations
   - Measure local kernel speedup
   - Measure end-to-end application speedup
   - Confirm bottleneck was actually fixed

## Master Orchestration

**MASTER_SKILL.md** - Coordinates all three skills in sequence:
## Structure
ml-pgo-skill/
├── MASTER_SKILL.md                    ← Load this into your agent
├── README.md                          ← This file
├── agent-skills/
│   ├── drg-profile-analyzer/SKILL.md
│   ├── optimization-suggester/SKILL.md
│   └── benchmark-validator/SKILL.md
├── drgpum-profiler/                   ← Full DrGPUM repository
│   ├── README.md
│   ├── bin/
│   ├── src/
│   └── python/
├── helpers/                           ← (Coming soon: Python utilities)
├── examples/                          ← (Coming soon: Sample optimizations)
└── reference/                         ← (Coming soon: GPU architecture guides)

## Quick Start

### 1. Install DrGPUM

```bash
cd drgpum-profiler
# Follow DrGPUM's installation instructions
# Test: drg --version
```

### 2. Profile Your Code

```bash
drg -o profile.csv python your_training_script.py
```

### 3. Load MASTER_SKILL.md Into Your Agent
Agent: "Load MASTER_SKILL.md and analyze profile.csv"

### 4. Follow the Three-Skill Workflow

- SKILL 1 analyzes the profile
- SKILL 2 recommends optimizations
- You implement the optimization
- SKILL 3 validates the improvement
- Loop if more optimization needed

## Golden Rules

1. **Profile First** - Never guess bottlenecks
2. **Diagnose Carefully** - Match to known patterns
3. **Validate Always** - Measure before/after
4. **Rank by Priority** - Impact / Effort ratio
5. **Stop When Returns Diminish** - Speedup < 5%

## Bottleneck Types

| Type | Indicator | Solution |
|------|-----------|----------|
| Memory-Bound | High bandwidth %, low SM % | Coalesce, fuse, use shared memory |
| Compute-Bound | Low bandwidth %, low SM % | Increase arithmetic intensity, fuse |
| Launch-Overhead | Many small kernels | Fuse kernels |
| I/O-Bound | Waiting for data | Prefetch, pipeline |

## Next Steps

1. Install DrGPUM in `drgpum-profiler/`
2. Profile your GPU code with `drg`
3. Load `MASTER_SKILL.md` into your agent
4. Use the three-skill workflow to optimize
5. Measure improvements with SKILL 3

## References

- **DrGPUM:** https://github.com/Lin-Mao/DrGPUM
- **NVIDIA CUDA:** https://docs.nvidia.com/cuda/
- **GPU Architecture:** See `reference/gpu-architecture.md` (coming soon)

---

**Ready to optimize your GPU kernels? Let's go!** 🚀
