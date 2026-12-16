# MedGemma 2 layer 0 · Held-out positions

**All 441 measurements on M5 passed the eager Transformers comparison.** Maximum absolute error was at most 7.75 × 10⁻⁷. The experiment used positions 17–28, three batch compositions, batch sizes 1/4/8, eight slots, one warm-up and seven repeats. C used two round-robin workers. We requested one BLAS thread. On Mac, threadpoolctl reported an empty library list. Measured commit `c15bc7a`.

With eight distinct inputs A achieved **1.24× over direct LRU** (543 → 401 expansions). B achieved **1.79× over the direct loop** (768 → 299 expansions), taking 370.94 ms versus 368.90 ms for dictionary grouping. Threaded NumPy C achieved **1.19× over dictionary grouping** with the same 299 expansions. This checks stability on held-out positions. See the [main report](../README.md) for the five-layer Mac/Ryzen replay and Numba.

[Raw data](measurements.csv) · [Medians](summary.csv) · [Environment and hashes](environment.json) · [Plot](speedup.svg)
