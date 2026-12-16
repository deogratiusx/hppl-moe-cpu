# C · CPU threads in the MedGemma 2 expert branch

> Development study · layer-zero scheduling and kernel experiments. See the [five-layer MedGemma 2 results on M5 and Ryzen](../team/README.md) for the final comparison.

**[Apple M5 and Google Colab Intel Xeon](x86/README.md)** · [Comparison](x86/comparison.png). With two workers, fused Numba sped up computation over NumPy by 3.19× and 3.46× respectively.

**[AC-powered comparison of NumPy, Numba and C++](jit/README.md)** · [Figure](jit/scaling.png) · [Colab x86](https://colab.research.google.com/github/deogratiusx/hppl-moe-cpu/blob/study/threads/results/C/jit/colab.ipynb). Use this series for the kernel discussion. Earlier studies follow.

**[ARM NEON kernel and scaling study](neon/README.md)** · [Figure](neon/scaling.png). With mixed B=8 the best six-step medians were 240.52 ms for NumPy and 58.48 ms for Fused. This optional M5 extension was outside the portable team run.

**[Adaptive decisions and Amdahl’s law](review/README.md)** · [Figure](review/review.png)

[Adaptive scheduling, RAM, caches and BLAS](diagnostics/README.md) · [Three schedulers](diagnostics/comparison.png). On dev positions 7–12 with eight distinct prompts, Adaptive used 44.5% less CPU time than eight round-robin workers while increasing latency by 5.9%. The original experiment below used positions 1–6.

**Eight threads on Apple M5 achieved 1.26× speedup and 15.8% efficiency.** Gains flattened after two threads. With eight distinct inputs the median fell from 136.14 to 130.35 ms (4.3%) between two and eight threads. Four threads were slower than two for every B=8 workload.

![Speedup and efficiency with eight inputs](scaling.png)

## Distinct prompts

Median milliseconds for six dev steps at B=8. Speedup and efficiency below refer to round-robin. Each policy uses its own single-worker baseline.

| Threads | Round-robin | Cost-based | Speedup | Efficiency | ms per group inside tasks |
|---:|---:|---:|---:|---:|---:|
| 1 | 164.27 | 164.87 | 1.00× | 100% | 1.32 |
| 2 | 136.14 | 142.30 | 1.21× | 60.3% | 1.96 |
| 4 | 142.82 | 147.65 | 1.15× | 28.8% | 3.92 |
| 8 | 130.35 | 130.54 | 1.26× | 15.8% | 6.78 |

The `group` control took 163.66 ms. All methods expanded weights 133 times. We chose `MOE_WORKERS=8` and `MOE_SCHEDULE=round_robin` as the default for this study using the lowest median for distinct prompts at B=8. At eight threads the two schedulers’ interquartile ranges overlapped. We chose the simpler cyclic policy.

## Scheduling

Our hypothesis was that expansion cost makes expert count more important than row count. We group (row, top-8 position) pairs by expert ID. For two workers and groups of 8, 1, 7 and 2 rows, round-robin assigns 15 and 3 rows. Balanced sorts by decreasing size and assigns each group to the least loaded worker. Each receives nine rows across two experts.

[Calibration](calibration.csv) used 28 pairs after four warm-up pairs. Median expansion U = 0.695 ms. Projection times P(1) = 0.425 ms and P(8) = 0.899 ms. The estimated cost for n rows is U + P(1) + (n − 1) × (P(8) − P(1)) / 7 ≈ 1.052 + 0.0678n ms. This two-point fit is specific to one CPU and excludes gathering and scheduling.

The [implementation](../../c_parallel.py) creates one pool per solve. Logical task j owns slot j. Each (row, k) has one writer. All jobs finish before reduction in router order. A slot becomes available once the previous group finishes. A single worker runs directly. Python groups assignments serially and NumPy can release the GIL during large operations. With eight workers, process CPU time reached 6.56 times elapsed time.

## Why balancing brought little speedup

With two threads the median of maximum task duration divided by mean duration minus one fell from 3.99% to 0.17%. Meanwhile, time per group rose from 1.96 to 2.13 ms. All workers can slow down together. At eight threads the imbalances were 16.3% and 18.9%, respectively.

The separate diagnostic ran three repeats of six steps. The final column divides summed, overlapping task durations by group count. With one round-robin worker, the median fraction outside `run_batch` was 0.00321. Assuming only this fraction stays serial and everything else scales ideally gives 7.82× by Amdahl’s law. We measured 1.26×. The Karp–Flatt effective fraction of 76.4% includes parallel overhead. [Calculations and assumptions](review/README.md). Under contention, cost per group grew 5.1×. Python code inside `run_batch` and pool creation and waits at p > 1 make the ideal estimate optimistic.

Each expansion reads 11.34 MiB of BF16 and writes 22.69 MiB of FP32. For 133 groups that is about 4.42 GiB of logical traffic before multiplication over six steps. Memory contention, slower cores and synchronization are possible explanations. Distinguishing them requires hardware counters and controlled placement. The M5 has four Super and six Efficiency cores. The OS assigned threads. We requested one BLAS thread, with the actual count unconfirmed by threadpoolctl.

## Verification and reproduction

[378 measurements](measurements.csv) used seven shuffled repeats after warm-up per variant. Maximum absolute error against Transformers was at most 3.36 × 10⁻⁷. [Tests](../../tests/test_c.py) cover 360 tiny calls, three schedulers, buffer reuse, pair ownership, slot limits and error propagation. [Summary](summary.csv) · [Task profile](tasks.csv) · [Environment](environment.json). The environment records the base commit before implementation. Commit `5785f3c` contains the measured version. We set each configuration explicitly and selected defaults afterwards.

Run from the repository root on macOS or Linux after [preparing MedGemma](../../docs/MEDGEMMA.md). Install Matplotlib for plots and choose a fresh directory.

```bash
python -m unittest tests.test_c
PYTHONPATH=. python results/C/measure.py --out runs/repeat-c
python -m pip install matplotlib
python results/C/analyze.py runs/repeat-c
```

To recalibrate, run `PYTHONPATH=. python results/C/calibrate.py`. It overwrites calibration.csv. The scheduler uses fixed pilot coefficients for comparability.

**Prediction before the shared test.** On the same M5 with mixed B=8 we expect 1.10–1.40× over group and less than 10% time savings from two to eight threads. The second prediction requires a run with MOE_WORKERS=2.

**Contributions.** Ivan chose the CPU parallelism question and approved the design. Codex prepared the implementation, tests, timings, plot and interpretation. The team planned to review the explanation before presenting.
