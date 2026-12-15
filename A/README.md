# A — Adaptive Aging LFU

## Hypothesis and implementation

The goal is to reduce expert-weight expansions without changing arithmetic or the FP32 slot budget. Frequency may protect useful experts from one-off requests; recency is preferable when the previous working set fits in the cache. `a_cache.solve` visits step → row → expert position, calls `project` once per assignment and uses the original `reduce_slots`. It starts in Aging LFU and switches to LRU if the preceding step had at most `capacity` distinct expert IDs. Frequencies include nonresident requests and are halved (integer floor, zero entries removed) before steps 4, 8, … (zero-based). A full frequency-mode cache evicts the least frequent resident, oldest first on ties. Metadata is local to each solve; no future assignments are consulted and no extra matrix bank is allocated. Metadata O(E + slots), frequency eviction O(slots); LRU eviction O(1). The first step and a sudden workload transition are limitations of the heuristic.

## Method and validation

Only `dev` was used for development and timing. `simulation.csv`, `sweep_simulation.csv`, `stress.csv` and [SWEEP.md](SWEEP.md) document earlier tuning, synthetic stress tests and auxiliary Linux experiments. The interval 4 was selected on Gemma dev for minimum pooled expansion count (B=8 scenarios contribute more requests); this is not independent validation. The timing sweep includes 16 configurations: serial, LRU, direct LRU, LFU and adaptive LFU with intervals 0/1/2/4/8, weighted LFU–LRU, 2Q-style and ARC-style implementations. Direct LRU avoids construction of the work dictionary in the original LRU; the arithmetic and request order are the same. Belady is an offline lower bound on misses, not a deployable method.

Nadya reproduced 9 regular and 3 extended unittest tests on her MacBook, including numerical agreement, hand-worked sequences, arbitrary capacities, tie rules, reset/repeated solve and access order. All 836 recorded Gemma timing rows passed benchmark validation (`DONE` in each run, maximum absolute error 2.145767e-6 in the sweeps; atol=rtol=2e-5 against Transformers reference). This is numerical validation of the expert branch, not clinical or full-model validation.

## Open-model control: actual Gemma 4 weights on Apple M4

Layer 0 of `google/gemma-4-26B-A4B-it`, model revision and weight/trace hashes in each `environment.json`. Apple M4, macOS, Python 3.14.6, NumPy 2.4.6, OpenBLAS one thread. 12 steps, B=1/8, mixed/shared, 4/8/16 slots (90.75/181.5/363 MiB). Three repeats after warm-up, shuffled methods; 576 timings in the sweep, 36 initial timings, 224 additional confirmation timings (7 repeats, B=8, 8 slots). All files in `mac_gemma/` are separate from the earlier Linux/tiny and synthetic proxy results. `plot_gemma.py` builds the two aligned memory-axis plots and the confirmation plot from the archived measurements. The per-method RSS recorded in the shared process is not an isolated memory peak; the plotted memory is only FP32 slots.

![Hit rate versus FP32 memory](gemma_hit_rate.png)

![Speedup versus FP32 memory](gemma_speedup.png)

Across 12 sweep cells, LRU expanded 2734 experts; Aging LFU (4) 2479; adaptive (4) 2201 (19.5% fewer than LRU); offline Belady 1751 in the matching trace simulation. Geometric mean speedup over the original LRU was 1.067 for adaptive (4), 1.088 for adaptive (0), 1.077 for ordinary LFU. Against the fastest of serial, LRU and direct LRU in each cell, adaptive (4) averaged 1.032. This is not a comparison with grouped/parallel methods. Differences of a few percent do not establish a winner; 4 is retained as a fixed candidate based on the miss objective and the reproducible workload-specific gain.

### Seven-repeat confirmation (8 slots, B=8)

| Workload / method | Median ms | Range ms | Expansions |
|---|---:|---:|---:|
| Mixed LRU | 609.792 | 608.268–642.577 | 472 |
| Mixed direct LRU | 612.455 | 609.197–635.343 | 472 |
| Mixed adaptive (4) | 513.068 | 511.850–533.794 | 350 |
| Mixed weighted | 512.395 | 511.590–530.016 | 347 |
| Shared LRU | 347.317 | 342.661–368.331 | 75 |
| Shared direct LRU | 344.895 | 339.832–358.746 | 75 |
| Shared Aging LFU (4) | 510.023 | 493.328–551.835 | 301 |
| Shared adaptive (4) | 355.819 | 341.571–375.882 | 75 |

Mixed: hit rate 38.54% → 54.43% and 25.85% fewer expansions; 1.1885× speedup (15.86% lower median time) versus LRU, 1.1937× versus direct LRU. The adaptive method beat both LRUs in all seven rounds, with disjoint observed timing ranges. Weighted is only 0.13% faster in median and its range overlaps. Shared: same hit rate (90.23%) as LRU, 0.9761× speedup versus LRU, 0.9693× versus direct LRU; no evidence of improvement. The adaptive switch prevents the 301 expansions of Aging LFU (4) (75 instead) and gives 1.433× speedup against that frequency-only policy.

![Repeat variability](gemma_confirmation.png)

### Separate profiling

`mac_gemma/profile_gemma8.txt`, cProfile of solve only (three calls per workload/method). Mixed: LRU unpack cumulative time 0.966 s (1416 calls), project 0.918 s (2304 calls); adaptive unpack 0.675 s (1050 calls), project 0.911 s (2304 calls). Roughly 30.1% less unpack time with unchanged project count; unpack was 50.9% of LRU profiled time. Shared: 225 unpack calls for both policies, project accounts for about 84% of total profiled time. The access function cumulative time is 5 ms (mixed) and 2 ms (shared) for adaptive, including nested work. Profile and benchmark times must not be mixed; nested cumulative times must not be double-counted. The profile supports an expansion-driven gain; it does not measure DRAM traffic or exact hardware stall causes.

## What failed and limitations

On the local tiny trial (mixed, B=8, 8 slots) 530 → 471 expansions but 20.666 → 20.584 ms (0.4% shorter, not convincing). The synthetic stress tests include abrupt hot-set changes and alternating working-set sizes where adaptation loses to LRU; these are not real model traces. Plain LFU performs poorly on shared when 8 slots can hold the per-step set. The adaptive rule also tends to become LRU for B=1 with >=8 slots and misses opportunities for persistent frequency reuse. On Gemma some sweeps differed substantially in absolute timing: initial mixed B=8 LRU 1480.572 ms, sweep 610.791 ms, confirmation 609.792 ms. System load/thermal/memory-state causes are unverified. Four-slot measurements are particularly noisy; report within-run ratios and do not infer absolute cross-run memory scaling. The seven-repeat confirmation covers only 8 slots and B=8 and reuses the same dev traces, not an independent workload. Dev/test are positions of the same synthetic texts, not independent documents. Only layer-0 expert replay is measured, not autoregressive end-to-end inference. No MedGemma weights were used for this report, and no combined cache/group/thread experiment has been performed. Public release must exclude weights, credentials, personal paths and private data.

## Frozen forecast for coordinator (not a measured result)

MedGemma 2 / held-out test: predict fewer expansions and likely lower solve time on mixed B=8, 8 slots (181.5 MiB), compared with LRU; expect weaker benefit at 16 slots and B=1. For shared B=8, 8 slots, expect near-LRU performance if the per-step set still fits, or a loss if prefixes diverge and the history-based switch lags. This is directional, conditional on routing locality and unpack costs, not a numerical promise. Do not tune on test. Coordinator runs the common test after merging and compares with all four controls on one machine.

## Reproduction

Run from repository root with fresh output directories:

```bash
python -m pip install -r requirements.txt
python -m pip install -r results/A/requirements-plot.txt
python -m unittest discover
python results/A/test_sweep.py
python weights.py
python bench.py --mode gemma --split dev --methods serial lru a_cache --slots 8 --batch 1 8 --workload mixed shared --steps 12 --repeat 3 --out runs/gemma8_repro
for slots in 4 8 16; do
  python results/A/run_sweep.py --mode gemma --slots "$slots" --repeat 3 --out "runs/sweep_gemma${slots}_repro"
done
python results/A/run_sweep.py --mode gemma --slots 8 --batch 8 --workload mixed shared --repeat 7 --out runs/gemma_confirm8_repro
python results/A/profile_a.py --mode gemma --slots 8 --repeat 3 --out runs/profile_gemma8_repro.txt
python results/A/plot_gemma.py
```

The plot command uses the archived Apple M4 files, not fresh `runs/` by default. Keep fresh experiments in separate directories and record their environment. The main entry point is `a_cache.solve(case, store)`, default aging interval 4 and no hard-coded capacity. All prior helper scripts and data remain unchanged by the final update.
