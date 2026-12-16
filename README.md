# MedGemma 2 on CPU

High Performance Python Lab final project · Skoltech

We studied how grouping tokens, caching converted weights and changing the matrix multiplication loop affect CPU inference in Google’s MedGemma 2 26B-A4B-it. The application is local clinical documentation. Our benchmark uses synthetic prompts and measures computational performance. The [layer-zero prompt translations](PROTOCOL.md#english-translations-of-the-synthetic-prompts) explain the original Russian test inputs.

## Run the project

Use Python 3.11 or 3.12. Run these commands from the repository root in a virtual environment. The synthetic examples need only a CPU and the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python bench.py --mode tiny --repeat 2 --methods serial lru group combined a_cache b_group c_parallel --out runs/quick-check
python report.py runs/quick-check
python plot.py runs/quick-check
```

Look for `DONE`, `summary.csv` and `speedup.svg` in the output directory. Choose a new output directory for each run. Bash and PowerShell can both run the commands above. Benchmark times depend on the machine.

To check the two Numba kernels and regenerate the figures from archived measurements, install the optional dependencies below. The check uses synthetic weights. Run it from the repository root.

```bash
python -m pip install numba matplotlib
PYTHONPATH=.:results/C/jit:results/C/neon python results/C/jit/check.py
python results/team/talk/figures.py
```

In PowerShell, set `$env:PYTHONPATH = '.;results/C/jit;results/C/neon'` before running `python results/C/jit/check.py`.

## What we measured

The full model ran on a Ryzen 5 5600U with stock llama.cpp and IQ2_M GGUF weights. With four synthetic prompts, we captured token vectors, selected expert IDs and routing coefficients. The replay evaluates the routed branch independently at layers 0, 7, 14, 22 and 29 with Google’s original BF16 expert weights. Both CPUs received identical replay inputs.

Every token has eight expert assignments in a layer. Several tokens may need the same expert, and a selected expert may reappear at the next step. Each implementation returns the same weighted sum of expert outputs. We changed how weights are reused and how that sum is computed.

| Contributor | Question | Implementation |
|---|---|---|
| Nadezhda Kulakova | Which converted weights should stay in RAM between steps? | [Adaptive eviction](a_cache.py) |
| Savva Shitsle | When can several tokens share one weight conversion? | [Grouping and restoration of router order](b_group.py) |
| Ivan Kutelev | How should workers share groups, and can we avoid building a full FP32 copy? | [Thread scheduling](c_parallel.py) and [Numba](results/C/jit/jit_kernel.py) |

Savva’s [Gemma 4 experiments](results/B/gemma/README.md) include a nine-repeat confirmation on eight distinct inputs. They are a separate layer-zero comparison. The table below uses the integrated MedGemma 2 replay.

## Results

The fastest tested configuration used dictionary grouping, two round-robin workers and Numba. Its multiplication loop widens one BF16 weight at the point of use, avoiding a full FP32 copy. Each value below is the median of 20 paired speedups across four prompts and five layers. Each pair uses median times from five measured rounds after warm-up.

| Comparison | Workload | Apple M5 | Ryzen 5 5600U |
|---|---|---:|---:|
| Grouped, fused Numba vs. direct serial NumPy | Input processing | 6.99× | 17.10× |
| Grouped, fused Numba vs. direct serial NumPy | Single-token steps | 5.85× | 10.42× |
| Fused Numba vs. full-copy Numba, both with two workers | Input processing | 2.71× | 5.70× |
| Fused Numba vs. full-copy Numba, both with two workers | Single-token steps | 4.33× | 7.56× |
| Stable grouping vs. direct serial NumPy | Input processing | 1.71× | 1.66× |
| Adaptive eviction vs. direct LRU | Input processing | 1.09× | 1.11× |

Stable grouping performed similarly to dictionary grouping. Adding LRU to the dictionary increased input-processing time by about 5% and improved single-token steps by 1.12× on M5 and 1.22× on Ryzen. The fused loop has no complete FP32 copy for that cache to retain.

The stock full-model test processed a 501-token input in 8.86 seconds to first visible text and generated 12.54 tokens/s. At 4,096 input tokens the respective medians were 81.53 seconds and 9.94 tokens/s. These are separate baseline measurements. The Python changes were evaluated at the expert-branch level. A full-engine speedup and clinical quality remain unmeasured.

## Verify the evidence

- [Raw measurements, paired results and controls](results/team/README.md) · [Benchmark method](results/team/METHOD.md) · [Pairwise CSV](results/team/comparisons.csv)
- [Correctness checks](VERIFICATION.md) · [Figure generation](results/team/talk/README.md) · [Full-model measurements](results/team/talk/full-model.csv)
- [MedGemma layer-zero reproduction](MEDGEMMA.md) · [Five-layer replay inputs and manifests](results/team/benchmark/README.md)

The unit tests cover a hand-calculated example, cache eviction, inverse permutation, worker ownership and reporting. Every timed five-layer replay was checked against serial NumPy. We cross-checked that reference with Hugging Face Transformers at ten points. The held-out layer-zero and prefix experiments also used a Transformers reference. The synthetic smoke test and figure regeneration run from this public checkout. Fresh real-weight tests require gated model access. The exact archived five-layer rerun also needs the recorded traces and expert arrays, which are kept outside Git.

**AI disclosure.** We used Codex for experiment design, code, tests, data analysis and presentation preparation. We challenged its assumptions, revised our benchmarks and checked results against independent references.
