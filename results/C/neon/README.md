# C · How weight expansion affects scaling

**With eight distinct inputs on M5, the best median fell from 240.52 to 58.48 ms (4.11×).** We measured six steps of the MedGemma 2 layer-zero expert branch at dev positions 7–12. This extension requires ARM NEON. The shared team solver uses NumPy. Full generation and clinical quality lie outside this experiment.

[Raw timings](raw.csv) · [Medians, quartiles and CPU time](summary.csv) · [Versions and checksums](environment.json)

![Time and speedup for eight distinct inputs](scaling.png)

## Hypothesis and design

The [diagnostics](../diagnostics/README.md) led us to ask whether avoiding full FP32 writes could improve scaling. Python groups assignments by expert at each step. The same [scheduler](../../../c_parallel.py) distributes groups cyclically, waits for workers and reduces results in the original order. Only the group handler changes.

1. **NumPy** calls Store.unpack and then project with NumPy multiplication.
2. **Separate** keeps Store.unpack and replaces both products with a custom C++ loop using ARM NEON.
3. **Fused** reads four source BF16 weights in that loop, widens them in registers with a 16-bit shift and immediately reuses them for each row. NumPy handles the activation between products. Weight precision stays fixed.

In the [kernel](kernel.cpp) each vfmaq_f32 updates four partial sum components. It uses four independent accumulators per row for 1–4 rows and two for 5–8 to limit register pressure. The [wrapper](native.py) checks shape, type and contiguity before passing pointers. It accepts groups of up to eight rows and widths divisible by 16. Python calls ctypes.CDLL. Weights are read-only and each assignment owns its output position.

Mixed B=8 produces 152 groups over six steps. Each expert uses 11.34 MiB of BF16 weights. A full expansion writes 22.69 MiB of FP32. Fusion eliminates about 3.37 GiB of logical temporary writes and subsequent reads over six steps. It can dispense with eight buffers totaling 181.5 MiB. Other variants still allocated them in the comparison process. Physical DRAM traffic and RSS savings remain unmeasured.

## Three comparisons

Median milliseconds for six steps with mixed B=8. Within each row S₈ = T₁ / T₈ and efficiency = S₈ / 8.

| Implementation | 1 | 2 | 4 | 8 | S₈ | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| NumPy | 349.60 | 251.06 | 240.52 | 312.88 | 1.12× | 14.0% |
| Separate | 337.93 | 223.49 | 227.10 | 222.03 | 1.52× | 19.0% |
| Fused | 142.10 | 83.09 | 79.79 | 58.48 | 2.43× | 30.4% |

- With eight workers NumPy/Fused is **5.35×**. Selecting each method’s best median over four limits gives **4.11×**. NumPy’s minimum at four threads is close to its two-thread time and the ranges overlap.
- Separate/Fused with eight workers gives **3.80×**. Changing weight loading and conversion with the same arithmetic helped in both series (3.53× and 4.51×). This comparison combines cache, conversion and write effects.
- Fused scaled **2.43×** from one to eight workers (2.46× and 2.40× by series). Gathering, Python calls, waiting and contention still cost time. Their individual effects are unknown. The earlier Amdahl estimate applies to the earlier kernel.

**Input sensitivity.** Fused took 11.89 ms with four workers and 12.81 ms with eight on a single request, with overlapping ranges. Eight shared-prefix prompts took 26.20 ms at eight workers and S₈ = 4.45×. The shared prefix yields 48 groups versus 152. Speedup depends on the workload.

**Limitations.** Two series each used seven shuffled rounds after warm-up. The table reports medians of all 14 timings and the plot shows the interquartile range. For Fused at eight workers on mixed B=8 this was 50.23–64.58 ms. Background load, frequency and placement varied. An earlier eight-thread NumPy run took 140.61 ms, so compare only within the new experiment and repeat on a dedicated machine. Both series reused dev inputs and left the team test split untouched.

## Reproduction

From the root on macOS arm64 after [preparing weights](../../../docs/MEDGEMMA.md), use Apple clang 21, Python 3.12, NumPy, threadpoolctl and Matplotlib. Choose a new output directory.

```bash
d=results/C/neon
mkdir -p runs/neon
clang++ -O3 -std=c++17 -mcpu=native -dynamiclib "$d/kernel.cpp" -o runs/neon/kernel.dylib
python -m unittest discover
PYTHONPATH=. python "$d/check.py" runs/neon/kernel.dylib
PYTHONPATH=. python "$d/measure.py" runs/neon/kernel.dylib runs/neon/repeat
python "$d/analyze.py" runs/neon/repeat
```

Rebuild summaries and figures from archived data on any platform with `python results/C/neon/analyze.py`. The timer covers solve_with including pool setup, planning and reduction. Compilation, warm-up, loading and validation run separately. We requested one BLAS thread.

All 504 timings passed bench.validate against Transformers with atol and rtol of 2×10⁻⁵. Maximum absolute error for Fused was below 6.56×10⁻⁷. [Additional checks](check.py) cover 32 matrix pairs, six invalid inputs and 324 tiny pairs across three schedulers. Both native paths agreed elementwise in these checks. The reference comparison permits rounding differences.

Ivan proposed testing the practical value of scheduling and chose the optimization direction. Codex implemented Python and C++, ran experiments and prepared checks, plots and analysis. Blockwise weight processing is established practice, as in the [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/34057). This experiment evaluates BF16 on ARM.
