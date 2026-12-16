# Figures for the HPPL presentation

Run from the root of the repository with Python 3.10+ and Matplotlib.

```bash
python -m pip install matplotlib
python results/team/talk/figures.py
```

The script generates the PNGs used in the slides. It reads only the measurements included here. For a fresh analysis of the five-layer timings, first run `python results/team/analyze.py results/team` and `python results/team/analyze_patterns.py results/team`.

| Figure | Source and calculation |
|---|---|
| [Time to first text](wait.png) | [Full-model timings](full-model.csv). Median seconds from request to first nonempty text chunk for each prompt length. Stock llama.cpp b13358, IQ2_M MedGemma 2 26B-A4B-it, Ryzen 5 5600U, six threads, 16 GiB, three warm runs, synthetic clinical notes. |
| [Routing](expert-path.png) and [grouping](group-example.png) | One token uses eight experts. The small example shows two assignments per token to illustrate the inverse permutation in [b_group.py](../../../b_group.py). |
| [CPU profile](profile.png) | [cProfile output](profile.csv), three calls to the direct loop after warm-up, Apple M5, layer 0, eight different prompts, 12 steps. The chart divides cumulative time in Store.unpack by total time in serial. To repeat with MedGemma weights, run `python results/team/talk/profile_serial.py`. |
| [Grouping speedups](grouping.png) | [Paired timings](../paired.csv), prefill. Both candidates use the same direct serial control. |
| [Eviction example](eviction.png) and [conversion counts](cache.png) | The illustration has two slots. [Layer-zero measurements](../patterns-summary.csv) use eight slots, eight prompts and 12 steps. Both CPUs had the same counts. |
| [Thread scheduling](workers.png) and [fusion](fusion.png) | [Worker ownership](../../../c_parallel.py) and [Numba multiplication](../../C/jit/jit_kernel.py). The IDs are illustrative. |
| [Speedups](speedups.png) | [Paired timings](../paired.csv), prefill. The first comparison holds NumPy fixed. The second holds the worker count and Numba fixed. |
| [Hand calculation](hand-check.png) | First row of [the independent arithmetic test](../../../test_verification.py). |

For both speedup figures, the point is the median of 20 ratios of medians. Each ratio uses the same layer, prompt and machine. The line covers the observed minimum and maximum across four prompts and five layers. The dashed line marks equal time. These ratios describe expert computation in a BF16 replay. The full model uses a different engine and weight format.
