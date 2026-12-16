# When adaptive scheduling increases latency

**Adaptive selected the faster option in 30 of 48 cases in the first run. Always using eight tasks matched 45 of 48.** We compared two and eight tasks in an eight-thread pool. Both choices used greedy balancing within each step on the MedGemma 2 26B-A4B-it layer-zero expert branch on Apple M5.

![Round-robin scaling on the left and selected versus faster task counts on the right](review.png)

Left panel uses dev positions 1–6 and right panel uses 7–12 of the same texts. A single number marks agreement with the lower median. An arrow leads from the selected to the faster option. For example, 2 → 8 means Adaptive would choose two tasks and eight ran faster.

## 1. Auditing individual decisions

The [previous experiment](../diagnostics/README.md) timed the entire `solve` call. Here we compare both choices on identical activations, IDs and coefficients at each step. The audit covers the two counts Adaptive actually selected for these inputs. The optimum among all four candidates (1, 2, 4 and 8) at each step remains open.

1. Eight scenarios times six positions give 48 decisions on overlapping texts. At B=1 half duplicates mixed and is excluded.
2. Create the pool and output array before timing. Shuffle positions and execution order for each repeat. One warm-up and 11 pairs per step give 528 pairs or 1,056 measurements per run.
3. Include Balanced grouping at fixed p, dispatch, computation, waiting and reduction. Compute the Adaptive decision outside the timer. Verify every output against Transformers using the [protocol](../../../docs/PROTOCOL.md).
4. For each scenario and position compare two medians over 11 repeats. A win can be a fraction of a percent. Agreement rates describe these inputs. A second run checks repeatability on the same machine.

| Metric | First run | Replication |
|---|---:|---:|
| Adaptive choices, 2 / 8 | 15 / 33 | 15 / 33 |
| Lower median, 2 / 8 | 3 / 45 | 1 / 47 |
| Adaptive matches | 30/48 (62.5%) | 32/48 (66.7%) |
| Matches with 8 fixed tasks | 45/48 (93.75%) | 47/48 (97.9%) |
| Pairs where eight won when Adaptive chose two | 165/165 | 163/165 |
| Median 100 × (T₂/T₈ − 1) in those pairs | +8.5% | +11.3% |

Eight tasks had the lower median at all 15 positions where Adaptive chose two in both runs. In the first run all three wins for two tasks came from shared prefixes at B=8, with margins below 1%. Close timings make the match count sensitive to repetition.

[Original pairs](steps.csv) · [48 decisions](decisions.csv) · [Replication pairs](replication/steps.csv) · [Replication decisions](replication/decisions.csv) · [Environment](../diagnostics/hardware.json)

### Anatomy of a prediction error

At position 9 for mixed B=8, the router selected 28 distinct experts for 64 assignments. The estimated time is the cost of the longest batch multiplied by a contention factor for p workers.

| p | Predicted ms | First-run median ms |
|---:|---:|---:|
| 1 | 30.37 | — |
| 2 | **25.685** | 27.92 |
| 4 | 28.06 | — |
| 8 | 25.905 | **25.36** |

The prediction favored two tasks by 0.22 ms. They actually took about 2.55 ms longer using unrounded values. Calibration measures full six-step calls including pool setup, then applies that factor to one step in a running pool. It also uses one factor for all group sizes at a given p. Either simplification can reverse close predictions. Their individual effects need separate tests.

**Practical choice.** We selected eight tasks for minimum latency on this machine. Adaptive targeted latency alone, yet traded higher latency for lower CPU time in the full call. Two fixed workers had similar latency with lower CPU cost. [Full comparison](../diagnostics/summary.csv).

## 2. Amdahl’s law

In this strong scaling test round-robin handles the same mixed B=8 dev positions 1–6, 133 groups and identical arithmetic. Only the worker limit p changes. At p=1 the median was 164.2745 ms.

If a fraction f of single-worker time remains serial and the rest divides evenly with zero overhead, the ideal speedup is

$$
T_p^{ideal}=T_1\left(f+\frac{1-f}{p}\right),\qquad
S_p^{ideal}=\frac{1}{f+(1-f)/p}.
$$

**Measurement.** For three separate calls at p=1 we subtracted the sum of six internal timers from `solve` time and divided the remainder by `solve` time. The median fraction outside `run_batch` was 0.0032107. This is `serial_fraction` in the [old summary](../summary.csv) and `external_fraction` in the [new table](scaling.csv).

**Assumption.** Substituting this value for f yields 7.824× for p=8, or about 21.0 ms. Python loops and memory accesses occur inside `run_batch`. Contention changes work costs and parallel execution adds pool setup, synchronization and waiting. The optimistic 7.824× estimate contrasts with a measured median of 130.35 ms. This gap tests the assumptions used in Amdahl’s formula.

| p | Median ms | Ideal speedup | T₁/Tₚ | Efficiency S/p | Karp–Flatt |
|---:|---:|---:|---:|---:|---:|
| 1 | 164.27 | 1.00× | 1.00× | 100% | — |
| 2 | 136.14 | 1.99× | 1.21× | 60.3% | 65.7% |
| 4 | 142.82 | 3.96× | 1.15× | 28.8% | 82.6% |
| 8 | 130.35 | 7.82× | 1.26× | 15.8% | 76.4% |

### Inverting the model with Karp–Flatt

What effective fraction would produce the observed speedup? Solve the same equation for f at p > 1.

$$
e_p=\frac{1/S_p-1/p}{1-1/p}=\frac{T_p/T_1-1/p}{1-1/p}.
$$

At p=8, (130.351583 / 164.2745 − 0.125) / 0.875 ≈ 0.764. The effective fraction combines serial work, overhead and scaling losses. It varies with p. Attributing 76.4% to the GIL or one line of code would require additional evidence. At p=1 the denominator is zero.

Profiled task time per group rose from 1.32 to 6.78 ms. The BF16 conversion microbenchmark reached roughly 93 and 92 GB/s with four and eight workers. These observations are consistent with memory contention. Physical DRAM traffic and cache misses require hardware counters. [Task profile](../tasks.csv) · [Diagnostics](../diagnostics/README.md) · [Amdahl and Karp–Flatt equations, p. 3](https://ece.uwaterloo.ca/~smzahedi/pub/hpca18.pdf#page=3).

## Reproduction

Run from the repository root with Matplotlib. The first command rebuilds tables and the plot directly from CSVs. Fresh measurements need [prepared MedGemma 2 data](../../../docs/MEDGEMMA.md) and a new directory.

```bash
python results/C/review/analyze_review.py
PYTHONPATH=. python results/C/review/step_check.py --out runs/review-new
python results/C/review/analyze_review.py runs/review-new
```

The right panel uses `steps.csv` from the selected directory. The left panel always uses the original [measurements](../measurements.csv) and C profile. Run `python results/C/review/analyze_review.py results/C/review/replication` for the archived replication.

Codex prepared the audit code, calculations, figure and interpretation. The [main report](../README.md) records the team’s prediction for the held-out test.
