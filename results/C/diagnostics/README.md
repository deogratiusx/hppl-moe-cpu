# MedGemma 2 · Choosing the worker count at each step

**Eight round-robin workers had the lowest total latency on Apple M5.** Adaptive used less CPU time than this configuration. Compared with two workers it saved little elapsed time at a much higher CPU cost.

![Elapsed time and CPU cost](comparison.png)

The [step-level audit](../review/README.md) repeated the same inputs twice. In both runs eight tasks had a lower median on all 15 steps where Adaptive chose two.

## Three schedulers on new positions

Each variant used identical inputs, eight FP32 slots and the same expansion count per scenario. The table shows medians of seven runs for six steps in layer 0 with eight different prompts. CPU ms sum process time across threads.

| Policy | Elapsed ms | Q1–Q3, ms | CPU ms |
|---|---:|---:|---:|
| group control | 178.76 | 175.93–180.15 | 178.61 |
| Round-robin, 2 | 150.25 | 149.72–151.53 | 288.29 |
| Round-robin, 4 | 152.82 | 152.26–153.05 | 551.12 |
| Round-robin, 8 | **140.61** | 139.49–142.43 | 933.04 |
| Balanced, 8 | 141.24 | 140.06–142.90 | 923.94 |
| Adaptive, up to 8 | 148.90 | 148.22–151.31 | 517.47 |

Adaptive chose 8, 2, 2, 8, 2, 2 tasks across steps. Compared with eight round-robin workers latency grew 5.9% and CPU time fell 44.5%. The elapsed ranges overlap with two workers. Two fixed workers used 44.3% less CPU time than Adaptive.

Summing medians across the eight scenarios gives each scenario equal weight.

| Policy | Total elapsed ms | Total CPU ms |
|---|---:|---:|
| Round-robin, 8 | 624.77 | 4104.65 |
| Balanced, 8 | 625.62 | 4120.74 |
| Adaptive | 652.50 | 2917.77 |
| Round-robin, 2 | 660.92 | 1276.40 |

For minimum latency in study C we retained `round_robin` with an eight-worker limit. With a tight CPU budget, test two workers under actual concurrent demand. Energy and simultaneous client capacity need separate measurements.

## Decision rule

1. Group assignments by expert at the current step. The number of distinct IDs determines group count. Batch size affects rows per group.
2. Sort once and simulate greedy balancing for each permitted p among 1, 2, 4 and 8. Bound p by `MOE_WORKERS`, slots and group count. Sum `1.05228 + 0.067762 × rows` per task and take the largest sum L(p).
3. Predict step time as L(p) × k(p). The empirical factors 0.899, 1.520, 3.320 and 5.376 capture contention and dispatch overhead. Choose the smallest prediction. Reuse the pool across steps and vary the submitted task count. A single task runs in the calling thread.
4. With 18 equal groups, the busiest worker has three groups at p=8 and nine at p=2. The adjusted costs are proportional to 16.13 and 13.68. The model picks two. It may overestimate contention for the last group after some workers finish.

[Calibration](../compare.py) uses earlier [Balanced timings](../measurements.csv) on dev positions 1–6. For each p the factor is the median across five scenarios of median solve time divided by the sum of L(p) over six steps. We excluded the duplicate half workload for B=1. The script checks factors before the run. Recalibrate on a new platform for local tuning.

The [comparison](comparison.csv) uses dev positions 7–12 of the same prompts with B=1, 4 and 8 and three prefix patterns, excluding the duplicate. Each scenario includes eight fixed configurations, Adaptive and group. We shuffle order, warm up once and time seven repeats including planning. All 560 measurements passed Transformers and expansion-count checks. Maximum absolute error was at most 7.16 × 10⁻⁷. [Per-step decisions](summary.csv) · [Settings](settings.json).

## Memory and BLAS

![Working set, streaming throughput and BLAS effects](hardware.png)

The [Mac](hardware.json) has 16 GiB unified memory, four Super cores with 128 KiB L1D each and a shared 16 MiB L2, and six Efficiency cores with 64 KiB L1D each and a shared 6 MiB L2. The OS placed workers.

**Caches.** [238 measurements](memory.csv) cover copying and the exact BF16 → FP32 operation from Store.unpack using reusable buffers. The working set includes input and output and ranges from 32 KiB to 256 MiB. From 8 to 32 MiB, single-thread copy throughput fell from 165.3 to 114.3 GB/s and conversion from 79.4 to 62.9 GB/s. The two matrices of one expert total 34.03 MiB across both formats and are processed in sequence. NumPy dispatch affects small buffers. The curves suggest locality effects. Measuring miss rates requires hardware counters.

**Bandwidth.** For 256 MiB we split the data equally among workers and warmed the pool. Logical throughput sums bytes read and written per second in decimal GB/s. Actual traffic at the memory controller may differ.

| Workers | Copy | BF16 expansion |
|---:|---:|---:|
| 1 | 102.25 | 61.01 |
| 2 | 126.36 | 85.53 |
| 4 | 125.80 | 93.30 |
| 8 | 129.76 | 92.41 |

Expansion throughput plateaued between four and eight threads, consistent with a bandwidth limit for this operation. Matrix work, task count and barriers also affect overall time.

**Apple Accelerate.** [180 measurements](blas.csv) used three blocks of four fresh processes with three timed repeats per setting after warm-up. We set BLAS limits before NumPy import and shuffled limits and outer pools. For a 2048 × 2048 FP32 multiplication, CPU time divided by elapsed time was 1.00 at limit 1 and about 1.98 at 2, 4 and auto. Median time fell from 9.52 to 8.37 ms from 1 to 2. This estimates effective parallelism over the interval. threadpoolctl could not report the Accelerate pool size.

With one outer worker on real groups of 1–8 rows the ratio stayed near 1.00 at all limits. With eight workers medians ranged from 131.1 to 132.6 ms across BLAS settings. All 144 MoE runs matched the reference. These shapes gave little reason to raise the BLAS limit above one. The diagnostic used positions 1–6. Compare absolute times within one series.

## Reproduction

Run from the root with prepared MedGemma 2 weights and Matplotlib. Use two new directories and execute scripts in order. To regenerate plots from archived CSVs, run the last command without the directory argument.

```bash
python -m unittest tests.test_c
PYTHONPATH=. python results/C/hardware.py runs/hw-repeat
PYTHONPATH=. python results/C/compare.py runs/schedule-repeat
cp runs/hw-repeat/*.csv runs/schedule-repeat/
python results/C/figures.py runs/schedule-repeat
```

To use the shared harness for a separate run on dev positions 1–6, run the following command.

```bash
MOE_SCHEDULE=adaptive MOE_WORKERS=8 python bench.py --mode medgemma --methods group c_parallel --workload mixed --batch 1 4 8 --steps 6 --repeat 3 --out runs/adaptive-example
```

Codex implemented the diagnostics, algorithm, tests and analysis at Ivan’s request. The shared test on positions 17–28 covers the integrated work of A, B and C.
