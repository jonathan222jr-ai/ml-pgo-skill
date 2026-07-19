# ML-PGO Research Framework - Unified Usage Guide

## Quick Start

Run all features with a single command:

```bash
python main.py demo
```

Or access individual features:

```bash
python main.py --help                    # Show all commands
python main.py memory                    # Memory system demo
python main.py report                    # Token tracking report
python main.py agent <profile.csv>       # Analyze single profile
python main.py batch <config.json>       # Process multiple benchmarks
```

## Installation

### 1. Clone/Extract the project

```bash
cd ml-pgo-research
```

### 2. Install dependencies

```bash
pip install anthropic
# Or install all dependencies:
pip install -r agent/requirements.txt
```

### 3. Set up API Key

```bash
export ANTHROPIC_API_KEY='your-api-key-here'
```

Or on Windows:
```cmd
set ANTHROPIC_API_KEY=your-api-key-here
```

## Features Overview

### 1. **Memory System** - Pattern Caching
Learn once, use many times with intelligent kernel pattern caching.

```bash
python main.py memory
```

**Capabilities:**
- Register GPU kernel signatures
- Find similar optimization patterns
- Cache proven optimizations
- Reduce redundant analysis

**Example Output:**
```
1. Registering kernel signatures...
   ✓ Registered: matmul_kernel
   ✓ Registered: softmax_kernel
   ✓ Registered: conv2d_kernel

2. Finding similar kernel patterns...
   Found 2 similar kernels to query
   ✓ matmul_kernel: 96.50% match
   ✓ conv2d_kernel: 84.20% match

3. Caching optimization case study...
   ✓ Cached optimization with 1.4x speedup
```

### 2. **Enhanced ML-PGO Agent** - Kernel Optimization
AI-powered optimization suggestions for GPU kernels.

```bash
python main.py agent                     # Demo mode
python main.py agent profile.csv         # Analyze your profile
```

**Capabilities:**
- Analyze GPU kernel profiles
- Identify performance bottlenecks
- Generate optimization suggestions
- Rank suggestions by potential impact
- Learn from each optimization

**Example:**
```bash
python main.py agent /path/to/gpu_profile.csv
```

**Output includes:**
- Memory utilization analysis
- Cache efficiency metrics
- Instruction parallelism report
- Ranked optimization suggestions
- Estimated speedup predictions

### 3. **Token Tracking & Reporting** - Cost Analysis
Monitor API usage and optimize costs.

```bash
python main.py report
```

**Metrics tracked:**
- Total tokens consumed
- Average tokens per request
- Input/output token ratio
- Cost per optimization
- Compression ratio
- Potential savings

**Output:**
```
Total tokens used: 2,450
Average per request: 817
Input/Output ratio: 1.54
Potential compression: ~20%
Estimated savings: 490 tokens
```

### 4. **Research Runner** - Batch Processing
Process multiple GPU benchmarks systematically.

```bash
python main.py batch config.json
```

**Configuration Format (config.json):**
```json
{
  "benchmarks": [
    {
      "name": "MatMul-A100",
      "baseline_csv": "profiles/matmul_baseline.csv",
      "optimized_csv": "profiles/matmul_optimized.csv",
      "hardware": "A100",
      "expected_speedup": 1.5
    },
    {
      "name": "Softmax-H100",
      "baseline_csv": "profiles/softmax_baseline.csv",
      "hardware": "H100",
      "expected_speedup": 1.8
    }
  ]
}
```

**Workflow:**
1. Load all benchmark configurations
2. For each benchmark:
   - Analyze profile using ML-PGO Agent
   - Generate optimization suggestions
   - Validate against optimized version (if provided)
   - Update learning patterns in memory
3. Generate comprehensive research report
4. Report total token savings and speedups

**Output:**
```
[1/5] Processing: MatMul-A100...
  ✓ Analyzed profile
  ✓ Generated 8 suggestions
  ✓ Validated optimization: 1.42x speedup
  ✓ Learned patterns for similar kernels

[2/5] Processing: Softmax-H100...
  ...
```

### 5. **Complete Demo** - All Features
Run all features together:

```bash
python main.py demo
```

This runs:
1. Memory system demonstration
2. Token tracking demo
3. Enhanced agent capabilities
4. Research runner overview

## Common Workflows

### Workflow 1: Analyze Single GPU Profile

```bash
# 1. Export your GPU profile to CSV
python main.py agent gpu_profile.csv

# 2. View the analysis results
# Results include:
# - Bottleneck analysis
# - Memory efficiency metrics
# - Optimization suggestions
# - Estimated speedup potential
```

### Workflow 2: Batch Process Multiple Benchmarks

```bash
# 1. Create configuration file
cat > benchmarks.json << EOF
{
  "benchmarks": [
    {
      "name": "Benchmark1",
      "baseline_csv": "bench1_baseline.csv",
      "hardware": "A100"
    },
    {
      "name": "Benchmark2",
      "baseline_csv": "bench2_baseline.csv",
      "hardware": "A100"
    }
  ]
}
EOF

# 2. Run batch processing
python main.py batch benchmarks.json

# 3. Check results in output directory
# Results saved to: /tmp/ml_pgo_results/
```

### Workflow 3: Monitor Token Usage

```bash
# During or after optimization runs
python main.py report

# See:
# - Total tokens used
# - Cost analysis
# - Compression ratios
# - Savings opportunities
```

### Workflow 4: Analyze Patterns

```bash
# Demonstrate pattern caching
python main.py memory

# Learn from cached patterns
# See how similar kernels can reuse optimizations
```

## Remote GPU Setup

For running on a remote GPU server:

### 1. Clone the repository

```bash
git clone <repo-url> ml-pgo-research
cd ml-pgo-research
```

### 2. Install dependencies

```bash
pip install anthropic
```

### 3. Set API key

```bash
export ANTHROPIC_API_KEY='your-key'
```

### 4. Run optimization

```bash
# Single command for complete optimization
python main.py batch your_benchmarks.json

# Or analyze single profile
python main.py agent your_gpu_profile.csv
```

### 5. Collect results

```bash
# Results are saved automatically
# Check output directory for reports
ls -la /tmp/ml_pgo_results/
```

## Examples

### Example 1: Quick Demo

```bash
python main.py demo
# Runs all features in sequence
# Estimated time: 30 seconds
```

### Example 2: Analyze Your Profile

```bash
python main.py agent /path/to/your_profile.csv
# Provides:
# - Detailed bottleneck analysis
# - Optimization suggestions
# - Estimated speedup: 1.2-2.0x
```

### Example 3: Batch Optimization

```bash
python main.py batch benchmark_config.json
# Processes multiple benchmarks
# Saves results to ml_pgo_results/
# Reports token savings and speedups
```

## Troubleshooting

### Issue: ANTHROPIC_API_KEY not set

**Solution:**
```bash
export ANTHROPIC_API_KEY='your-actual-key'
python main.py demo
```

### Issue: Profile file not found

**Solution:**
```bash
# Check file path
ls -la /path/to/profile.csv

# Use absolute path
python main.py agent $(pwd)/profile.csv
```

### Issue: No API responses

**Possible causes:**
1. Invalid API key - check your key is correct
2. Network issues - verify internet connection
3. API quota exceeded - check your account limits

**Solution:**
```bash
# Test API connection
python -c "from anthropic import Anthropic; print('API OK')"

# Check API key validity
echo $ANTHROPIC_API_KEY
```

### Issue: Out of memory on large profiles

**Solution:**
```bash
# Process in smaller batches
# Split your config.json into smaller files
# Run separately:
python main.py batch config_part1.json
python main.py batch config_part2.json
```

## Output Locations

All outputs are saved to:
```
/tmp/ml_pgo_results/  (Linux/Mac)
C:\Users\<user>\AppData\Local\Temp\ml_pgo_results\  (Windows)
```

Each run creates:
- `optimization_results.json` - Detailed results
- `token_report.json` - Token usage statistics
- `learning_curve.json` - Model learning progress

## Performance Tips

1. **Use cached patterns**: First run learns patterns, subsequent runs are faster
2. **Batch similar kernels**: Process kernels with similar characteristics together
3. **Monitor tokens**: Check `python main.py report` to optimize API usage
4. **Enable learning**: Let the system learn from each optimization for better suggestions

## Next Steps

1. ✅ Install dependencies: `pip install anthropic`
2. ✅ Set API key: `export ANTHROPIC_API_KEY='...'`
3. ✅ Run demo: `python main.py demo`
4. ✅ Analyze your profile: `python main.py agent your_profile.csv`
5. ✅ Monitor usage: `python main.py report`

## Support & Documentation

- **Quick Start**: See `agent/QUICKSTART.md`
- **Integration Guide**: See `agent/INTEGRATION_GUIDE.md`
- **Memory System**: See `agent/README.md`
- **Architecture**: See `agent/REBUILT_ARCHITECTURE.md`

## License

See LICENSE file in project root.
