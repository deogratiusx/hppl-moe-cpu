# C · How much does Numba help on CPU?

**Apple M5 on AC power.** We measured the MedGemma 2 layer-zero expert branch on dev positions 7–12. For eight distinct inputs, converting weights within the Numba multiplication loop reduced median time from 158.37 to 30.29 ms (5.23× over NumPy). Our C++/NEON kernel took 26.64 ms. This study covers expert computation only.

[Open x86 Colab](https://colab.research.google.com/github/deogratiusx/hppl-moe-cpu/blob/study/threads/results/C/jit/colab.ipynb) · [Measurements](raw.csv) · [Summary](summary.csv) · [Median ratios](ratios.csv) · [Environment](environment.json)

![Median time and scaling of five implementations](scaling.png)

## Reading the experiment

Each method uses the same round-robin assignment, Python reduction, routes and source weights. The first uses NumPy with native Accelerate. For each of Numba and C++, we first expand BF16 matrices to FP32 with Store.unpack, then compare against widening during multiplication.

| Implementation | 1 worker | 2 | 4 | 8 | T₁/T₈ |
|---|---:|---:|---:|---:|---:|
| NumPy | 212.29 | 170.76 | 171.35 | 158.37 | 1.34× |
| Numba with copy | 232.14 | 144.64 | 111.64 | 103.51 | 2.24× |
| Fused Numba | 90.68 | 53.56 | 39.48 | 30.29 | 2.99× |
| C++ with copy | 192.55 | 123.34 | 109.99 | 99.37 | 1.94× |
| Fused C++ | 79.77 | 46.06 | 33.50 | 26.64 | 2.99× |

[Numba](jit_kernel.py) compiles one function for two weight types. It shifts two-byte values and reads the bits as FP32, or uses existing four-byte FP32 values. The native loop releases the GIL and ThreadPoolExecutor supplies parallelism. We check numerical tolerances because the compiler may reassociate sums and contract multiply-add operations. Numba computes a separate dot product for each row. [NEON](../neon/kernel.cpp) explicitly reuses four weights across all rows in a group. This implementation difference also affects timings.

**Fusion with eight workers** gave 3.42× within Numba and 3.73× within C++. With one worker, Numba using a full copy was slower than NumPy. Both implementations improved most when we removed the temporary matrix. Physical DRAM traffic remains unmeasured.

**Workload sensitivity.** Lowest median time in ms across four worker limits per implementation.

| Inputs | NumPy | Numba fused | C++ fused | NumPy / Numba |
|---|---:|---:|---:|---:|
| One | 34.33 | 6.58 | 6.71 | 5.22× |
| Eight distinct | 158.37 | 30.29 | 26.64 | 5.23× |
| Eight with a shared instruction | 56.83 | 23.31 | 18.92 | 2.44× |

With one input the Numba/C++ interval of 0.91–1.03 includes parity. With shared prefixes, more rows use each matrix, which may favor explicit reuse in NEON.

## Repeatability

The [timing](measure.py) covers all of solve_with, including the pool, grouping, activation and reduction. Each of two independently shuffled series had a warm-up and seven rounds. Compiled signatures stayed fixed during timing. All 840 measurements passed Transformers checks with atol and rtol of 2×10⁻⁵. Maximum absolute error was below 7.16×10⁻⁷. Seven core tests passed. JIT and NEON each passed 324 tiny pairs, 32 matrix pairs and six invalid inputs.

We divide pooled medians over 14 observations. For eight distinct inputs and eight workers the two separate NumPy/fused Numba ratios were 5.03× and 4.94×. The ratio of pooled medians can fall outside this range. The [analysis](analyze.py) resamples whole rounds with replacement within each series 10,000 times. The 5.23× estimate has a conditional 95% interval of 4.95–5.26×. This reflects variation within these series only. For best configurations we reselect the minimum median in each sample.

All seven snapshots show AC power, low power mode disabled and no thermal warnings. Exact clocks, die temperature and core placement were unrecorded. The [previous run](../neon/README.md) measured 312.88 ms with eight NumPy workers and lacked power metadata. We keep the series separate because the rerun cannot isolate the effect of power.

## Additional scheduler check

[140 separate measurements](schedules.csv) on mixed B=8 with a limit of eight and 14 shuffled repeats after warm-up. [Environment](schedule_env.json). All outputs matched Transformers. Single-threaded group took 263.92 ms.

| Kernel | Round-robin | Balanced | Adaptive |
|---|---:|---:|---:|
| NumPy | 156.68 | 157.19 | 208.08 |
| Numba fused | 31.43 | 30.94 | 44.75 |
| C++ fused | 28.39 | 27.29 | 39.71 |

The first two policies were close. Adaptive used the old NumPy calibration and was slower on both new kernels. Recalibration remains untested. The main comparison retains its original control.

## Repeat on Mac

From the repository root after [preparing MedGemma](../../../docs/MEDGEMMA.md), use Python 3.12 and Apple clang 21. Connect AC power, disable Low Power Mode and choose fresh output directories.

```bash
python -m pip install numpy==2.5.4 numba==0.68.1 llvmlite==0.50.0 threadpoolctl==3.8.0 matplotlib==3.11.2
d=results/C/jit
export PYTHONPATH=.:results/C/neon
mkdir -p runs/ac
clang++ -O3 -std=c++17 -mcpu=native -dynamiclib results/C/neon/kernel.cpp -o runs/ac/kernel.dylib
python -m unittest discover
python "$d/check.py" runs/ac/kernel.dylib
python "$d/measure.py" runs/ac/kernel.dylib runs/ac/repeat
python "$d/analyze.py" runs/ac/repeat
python "$d/schedules.py" runs/ac/kernel.dylib runs/ac/schedules-repeat
```

To regenerate published results without weights use NumPy, Matplotlib and `python results/C/jit/analyze.py`.

## Colab and portability

The [notebook](colab.ipynb) pins the code revision and checks AVX2 and FMA. The first two cells work without weights. A full run requires MedGemma access and HF_TOKEN in Colab Secrets. The [x86 port](avx2.cpp) uses eight values per register versus four on ARM. We checked 32 synthetic matrix pairs locally under Rosetta. The [Intel Xeon comparison](../x86/README.md) used the same inputs. Colab CPUs and quotas vary between sessions, as described in the [Colab FAQ](https://research.google.com/colaboratory/faq.html). For the team comparison run all three methods in one integrated bench.py process. The notebook covers C on dev only.

Ivan proposed testing Python’s contribution, power settings and portability. Codex wrote both Numba specializations, the AVX2 port, tests and analysis, measured the Mac runs and prepared the materials.
