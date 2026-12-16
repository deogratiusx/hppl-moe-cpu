# Reproduce the figures for MedGemma on a CPU

Use Python 3.10 or later from the repository root. The figures use the archived data, so rebuilding them requires no model download.

```bash
python -m pip install numpy matplotlib
python results/team/talk/figures.py
```

[figures.py](figures.py) draws the diagrams and calls [plots.py](plots.py) and [impact.py](impact.py). The command writes twelve PNGs, including the previous deck’s wait plot. The cover illustration was generated separately. The slides use these images at their original aspect ratios. The tables and code excerpts remain editable in the slides.

| Slide | Figure or table | How to check it |
|---|---|---|
| 3 | [CPU and GPU](processors.png) | Conceptual compute and memory diagram. Unit counts are illustrative. No GPU was timed. |
| 4 | [Routed branch](expert-path.png) | [core.py](../../../core.py), project and reduce_slots. The example IDs stand for three of eight selected experts. The dashed region excludes attention, router and shared network. Normalisation and residual connections are omitted. |
| 5 | Related work | [Sources for our three research questions](../../../docs/TALK.md). Only llama.cpp ran the full model. |
| 6 | [Team workflow](teamwork.png) | The three [role descriptions](../../../docs/tasks) use the same [Python interface](../../../docs/PROTOCOL.md). The [common harness](../benchmark/compare_replay.py) compares implementations on both hosts. |
| 8 | Replay setup | [Window selection](../benchmark/depth_replay.py) and [benchmark](../benchmark/compare_replay.py). Each prompt uses 48 input positions and 24 single-token steps at each of five depths. |
| 9 | Serial profile | [cProfile output](profile.csv). Three calls after warm-up, M5, layer 0, eight inputs, 12 steps. Divide cumulative unpack time by serial time. To repeat with the model files, run `python results/team/talk/profile_serial.py`. |
| 10 | [Gather and scatter](group-example.png) | [Grouping implementation](../../../b_group.py). Two assignments per token keep the example small. The benchmark uses eight. |
| 11 | [Time by batch size](grouping.png) | [Held-out positions](../held-out/measurements.csv), mixed inputs on M5, layer 0. Median and full range of seven timings per method and batch size. The five-layer result below the chart comes from a separate replay. |
| 12, 13 | [Eviction example](eviction.png) and conversion counts | [Cache policy](../../../a_cache.py). Two slots in the diagram and eight in the [layer-zero experiment](../patterns-summary.csv). Both machines returned the same counts. |
| 14, 15 | [Scheduling results](../../C/diagnostics/README.md), [worker ownership](workers.png) and [weight conversion](fusion.png) | [Thread pool](../../../c_parallel.py) and [Numba multiplication](../../C/jit/jit_kernel.py). The full FP32 buffer contains 3 × 2,816 × 704 four-byte values per expert. |
| 16 | [Thread scaling](scaling.png) | Layer 0, eight mixed inputs. [M5](../../C/jit/raw.csv) and [Ryzen](ryzen-scaling.csv) each contribute 14 runs per configuration. Within each implementation divide the median one-worker time by the median at each worker count. Whiskers cover the middle 50% of ratios with the same numerator. |
| 17 | [Effect of avoiding the copy](speedups.png) | [Paired timings](../paired.csv), fusion_at_2. Both Numba kernels use two workers. Points show the median of four prompt-specific speedups at each depth. Whiskers give their minimum and maximum. The dashed line marks equal time. |
| 18 | Numerical checks | [Hand calculation and deliberately reversed gates](../../../tests/test_verification.py), [independent reference](../benchmark/transformers-check.csv) and [verification protocol](../../../docs/VERIFICATION.md). |
| 19 | Interaction of grouping and LRU | Sum expanded counts in [cell-medians.csv](../cell-medians.csv) for group and combined once per layer and prompt on each machine. The time ratio comes from group_with_lru_vs_group. |
| 20 | [Common baseline](impact.png) | [impact.py](impact.py) pairs each method with serial_direct. Dots show medians and whiskers show the interquartile range across 20 pairs. The axis doubles at each tick. The last three methods use dictionary grouping and two workers. |
| 21 | Expert results and stock model | The final expert comparison uses fusion_vs_serial. [Full model timings](full-model.csv) cover three warm runs per length on Ryzen with stock llama.cpp b13358, IQ2_M, six threads and synthetic records. Compute separate medians for first visible text and generation rate. |

The five-layer headlines on slides 11, 13 and 17 use [comparisons.csv](../comparisons.csv). The respective controls are serial execution, direct LRU and the two-worker Numba kernel with a full copy. Each value is the median of 20 paired ratios across five layers and four prompts. Each pair uses five repetitions per implementation. These effects overlap and cannot be multiplied. The stock full-model engine never ran these Python changes.

To rebuild the paired summaries, run `python results/team/analyze.py results/team` and `python results/team/analyze_patterns.py results/team` before generating the figures. The older profile, cache and hand-check PNGs belong to the previous talk. Their replacements are the tables and calculation on slides 9, 13 and 18.
