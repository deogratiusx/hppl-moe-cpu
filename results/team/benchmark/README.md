# Reproducing the Mac and Ryzen experiments

Start with the [results](../README.md) and [verification](../../../docs/VERIFICATION.md). To regenerate the published analysis from archived timings, run these commands from the repository root with NumPy and Matplotlib. This step requires no model weights.

```bash
python results/team/analyze.py results/team
python results/team/analyze_patterns.py results/team
```

[compare_replay.py](compare_replay.py) is the exact harness whose SHA-256 appears in both exports. [check_routing_patterns.py](check_routing_patterns.py) tests shared and distinct prefixes. Use a clean checkout of C at `1a39ff9e56375be188eac11900ecf7ba53c51f78` to repeat the original experiment. Copy this directory into a separate benchmark directory. Extract `a_cache.py` from `9ad7d67` and `b_group.py` from `db27820` into that directory. Prepare the standard MedGemma 2 layer-zero cache in the C checkout using the [model guide](../../../docs/MEDGEMMA.md).

The five-layer run also requires the original replay bundle with `routes.csv`, `vectors.bin`, `scales.npz`, `fixtures.json`, `PLAN.md` and matrices with manifests in `banks/<layer>/`. We store traces and weights separately from the public repository. Verify them against the [input manifest](trace-hashes.json). The [public smoke test](../../../README.md) uses synthetic weights. A fresh MedGemma benchmark requires model access.

From the root of the original C checkout on macOS, set `bench_dir` and `trace_root` to absolute paths.

```bash
export PYTHONPATH="$bench_dir:$PWD:$PWD/results/C/jit:$PWD/results/C/neon"
python -u "$bench_dir/compare_replay.py" "$trace_root" runs/replay-repeat
python -u "$bench_dir/check_routing_patterns.py" runs/pattern-repeat
```

In Windows PowerShell use the same checkout and directory order in `PYTHONPATH` with semicolon separators. The [power adapter](run_benchmark.py) calls the Windows API. Use a fresh output directory for each run.
