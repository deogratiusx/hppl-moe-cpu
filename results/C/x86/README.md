# C · Intel Xeon replication in Google Colab

**At two workers fused Numba delivered 3.46× over NumPy on Xeon and 3.19× on Apple M5.** Avoiding a full copy helped on x86. More threads offered little additional benefit on this VM.

[Comparison](comparison.csv) · [Colab](https://colab.research.google.com/github/deogratiusx/hppl-moe-cpu/blob/study/threads/results/C/jit/colab.ipynb) · [Raw timings](raw.csv) · [Quartiles](summary.csv) · [Ratios and intervals](ratios.csv) · [Environment](environment.json) · [Mac series](../jit/README.md)

![Eight distinct inputs on different time scales. Shading on the right marks worker counts above the visible CPU count.](comparison.png)

## Experimental setup

Both systems ran dev positions 7–12 of the first MedGemma 2 text layer’s expert branch. Batch latency in milliseconds includes Python, round-robin scheduling, pool setup, matrix operations and reduction. Warm-up, compilation, file preparation and verification ran outside the timer. We shuffled two series of seven rounds each. Generation speed and clinical quality remain unmeasured here.

| Parameter | Apple M5 | Colab CPU |
|---|---|---|
| System | macOS arm64, AC power | Linux x86-64, Intel Xeon 2.20 GHz |
| Available CPUs | 10 cores of two types | 2 logical CPUs with one core ID in the guest OS |
| Python | 3.12.14 | 3.13.18 |
| Matrix library | Accelerate, 1 thread requested | OpenBLAS 0.3.34.106.0, 1 thread |
| C++ | Apple clang 21, NEON, 4 FP32 | g++ 13.3, AVX2 and FMA, 8 FP32 |

Both used NumPy 2.5.4, Numba 0.68.1 and llvmlite 0.50.0. Colab CLI used a temporary CPU session with identical copies of both BF16 banks, inputs and reference. The [comparison script](compare.py) checks model and shared source hashes, run order and group counts. Four or eight workers shared two virtual CPUs. Guest OS information leaves physical topology unknown. Absolute times alone cannot isolate architecture effects.

## Eight distinct texts

Colab medians across 14 repeats. The last two columns give speedups over local NumPy with two workers on both sides.

| Kernel | 1 | 2 | 4 | 8 | Xeon, 2 | M5, 2 |
|---|---:|---:|---:|---:|---:|---:|
| NumPy | 1300.27 | 1057.35 | 1057.28 | 1068.64 | 1.00× | 1.00× |
| Numba with copy | 1214.74 | 988.42 | 982.44 | 979.83 | 1.07× | 1.18× |
| Numba fused | 349.68 | 305.66 | 300.40 | 302.28 | 3.46× | 3.19× |
| C++ with copy | 1176.78 | 911.94 | 913.96 | 922.74 | 1.16× | 1.38× |
| C++ fused | 294.96 | 238.31 | 233.97 | 251.10 | 4.44× | 3.71× |

**Effect of fusion.** With two Xeon workers, full-copy versus fused Numba gives 988.42 / 305.66 = 3.23× and C++ gives 911.94 / 238.31 = 3.83×. Fusion already yields 3.47× in single-worker Numba. Thread distribution alone cannot explain this result. We did not measure physical memory traffic.

**Scaling.** Fused Numba scaled by 1.16× from one to eight workers on Xeon and 2.99× on M5. Xeon medians for 2, 4 and 8 differed by less than 2%. Four workers had the lowest pooled median but separate series measured 288.75 and 427.42 ms. Two workers are a reasonable starting point on this VM. Resampling whole rounds within each series gave a conditional 95% interval of 2.82–4.34× for NumPy/fused Numba at two workers. This describes the observed sessions only.

## Workload sensitivity

We selected the best pooled median for each method and divided the best NumPy median in that row by it. This descriptive dev comparison lacks independent validation of the chosen worker limit.

| Inputs | Numba on M5 | Numba on Xeon | C++ on M5 | C++ on Xeon |
|---|---:|---:|---:|---:|
| One | 5.22× | 4.59× | 5.11× | 4.47× |
| Eight distinct | 5.23× | 3.52× | 5.94× | 4.52× |
| Eight with shared prefix | 2.44× | 1.65× | 3.00× | 2.61× |

With one input Numba and C++ were close on Xeon (57.49 and 58.98 ms). For shared prefixes C++ was faster (154.00 versus 242.90 ms). C++ reuses a weight block across rows, while Numba processes rows in sequence. A shared prefix yields 48 groups versus 152 for the same 384 assignments. Isolating this explanation requires controlling loop order.

## Separate scheduling study

[140 measurements](schedules.csv) · [Medians](policies.csv) · [Conditions](schedule_env.json). At limit eight and mixed B=8, Xeon fused Numba medians were 292.32, 293.19 and 291.00 ms for round-robin, Balanced and Adaptive. Fused C++ took 231.92, 226.51 and 230.60 ms respectively. The small gaps give little reason to choose a more complex policy. The older Adaptive performed worse on M5. We reused its coefficients on x86.

## Verification and reproduction

All 840 main and 140 supplementary Xeon results matched Transformers with maximum absolute error below 6.56 × 10⁻⁷. Seven project tests passed. Each kernel family passed 324 tiny pairs, 32 matrix pairs and six negative checks. The AVX2 build passed a separate 32-pair test. All inputs came from dev.

Run the [notebook](../jit/colab.ipynb) on x86-64 with AVX2 and FMA. MedGemma access is required to regenerate inputs and reference outputs. Check hashes before comparing across libraries or machines. The published CLI run used identical prepared files and a [fixed code revision](https://github.com/deogratiusx/hppl-moe-cpu/tree/dae47e0ef9dca96d55f2b2d3a6e432e301e7ec04). This comparison covers C only.

Regenerate the published tables and figures from the root with NumPy and Matplotlib 3.8+.

```bash
python results/C/jit/analyze.py results/C/x86
python results/C/x86/compare.py
```

Ivan proposed checking x86 portability. Codex implemented the port, ran the Colab measurements and performed verification and analysis.
