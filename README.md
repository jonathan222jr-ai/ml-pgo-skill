# ML-PGO Research Project

A comprehensive research project combining Claude AI agents with Profile-Guided Optimization (PGO) profiling for machine learning workloads.

## Project Structure

This repository consolidates three complementary components:

```
ml-pgo-research/
├── agent/                      # Main Claude AI Agent (ml-pgo-agent-v1)
│   ├── ml_pgo_agent.py        # Core agent implementation
│   ├── README.md              # Agent-specific documentation
│   ├── SKILL.md               # Agent skill definitions
│   ├── REBUILD_SUMMARY.md     # Build and rebuild procedures
│   ├── QUICKSTART.md          # Quick start guide
│   ├── helpers/               # Helper utilities
│   ├── examples/              # Usage examples
│   ├── requirements.txt       # Python dependencies
│   └── pgo_results.json       # Sample PGO results
│
├── profiler-base/             # Base DRGPUM Profiler (ml-pgo-skill)
│   ├── drgpum-profiler/       # Dr. GPU profiler implementation
│   └── [Profiling tools and configurations]
│
├── profiler-enhanced/         # Enhanced DRGPUM Profiler (ml-pgo-skill-enhanced)
│   ├── drgpum-profiler/       # Enhanced profiler version
│   └── [Improved profiling tools and configurations]
│
├── skills/                    # Agent Skills and Implementations
│   ├── base-skills/           # Base skill implementations
│   └── enhanced-skills/       # Enhanced skill implementations
│
├── SKILL_BASE_README.md       # Documentation for base skills
├── SKILL_ENHANCED_README.md   # Documentation for enhanced skills
├── IMPROVEMENTS.md            # Improvements and enhancements log
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## Components Overview

### 1. Claude AI Agent (agent/)
The core Claude AI agent implementation that orchestrates the PGO profiling and optimization workflow. This is a fully functional agent capable of:
- Interfacing with ML workloads
- Coordinating profiling operations
- Interpreting profiling results
- Providing optimization recommendations

**Key Files:**
- `ml_pgo_agent.py` - Main agent code
- `pgo_results.json` - Sample output and results format

**Get Started:**
See `agent/QUICKSTART.md` and `agent/README.md`

### 2. Profilers
Two profiler implementations are included for different use cases:

#### Base Profiler (profiler-base/)
The original Dr. GPU profiler implementation with core functionality for performance profiling.

#### Enhanced Profiler (profiler-enhanced/)
An improved version with enhanced capabilities and optimizations for more detailed analysis.

Both profilers include:
- HPCToolkit integration
- Torch monitoring capabilities
- RedShow profiling tools
- Support for GPU and CPU profiling

### 3. Agent Skills (skills/)
Modular skill implementations that extend the agent's capabilities:

- **Base Skills** - Core functionality implementations
- **Enhanced Skills** - Advanced and improved skill implementations

See `SKILL_BASE_README.md` and `SKILL_ENHANCED_README.md` for detailed documentation.

## Quick Start

### Prerequisites
- Python 3.8 or higher
- CUDA toolkit (for GPU profiling)
- Required system libraries (see specific component READMEs)

### Installation

1. Clone the repository
```bash
git clone https://github.com/yourusername/ml-pgo-research.git
cd ml-pgo-research
```

2. Install agent dependencies
```bash
cd agent
pip install -r requirements.txt
```

3. For profiler setup, see respective profiler documentation:
   - `profiler-base/README.md` (if exists)
   - `profiler-enhanced/README.md` (if exists)

### Running the Agent

See `agent/QUICKSTART.md` for detailed instructions.

## Documentation

- **Agent Documentation:** See `agent/README.md` and `agent/SKILL.md`
- **Skills Documentation:** See `SKILL_BASE_README.md` and `SKILL_ENHANCED_README.md`
- **Improvements Log:** See `IMPROVEMENTS.md` for enhancements and changes
- **Build Information:** See `agent/REBUILD_SUMMARY.md`

## Key Features

- ✅ Claude AI-powered optimization agent
- ✅ Comprehensive GPU/CPU profiling capabilities
- ✅ Multiple profiler implementations for comparison
- ✅ Modular skill-based architecture
- ✅ Integration with HPCToolkit and RedShow
- ✅ JSON-based results export
- ✅ Detailed analysis and recommendations

## Research Applications

This project is designed for:
- Machine learning performance optimization research
- GPU utilization analysis
- Profile-Guided Optimization (PGO) studies
- AI-assisted performance tuning
- Comparative profiling studies

## Contributing

For research contributions, please:
1. Create a feature branch
2. Document changes in `IMPROVEMENTS.md` if significant
3. Ensure backward compatibility
4. Include examples if adding new features

## License

[Specify your license here]

## Citation

If you use this research in publications, please cite:
```
[Your citation format here]
```

## Contact & Support

For questions or issues, please:
- Check existing documentation in the component READMEs
- Review examples in the `agent/examples/` directory
- Consult `IMPROVEMENTS.md` for recent changes

## Project Status

- Agent Implementation: ✅ Production Ready
- Profilers: ✅ Functional
- Skills System: ✅ Operational
- Full Integration: ✅ Complete

## Related Documentation

- Base Skills: `SKILL_BASE_README.md`
- Enhanced Skills: `SKILL_ENHANCED_README.md`
- Build Details: `agent/REBUILD_SUMMARY.md`
- Recent Improvements: `IMPROVEMENTS.md`
- Quick Start: `agent/QUICKSTART.md`

---

**Last Updated:** July 2026

For the most up-to-date information, please refer to individual component README files.
