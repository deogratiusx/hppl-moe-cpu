# MedGemma 2 on CPU

High Performance Python Lab · Skoltech · Nadezhda Kulakova, Savva Shitsle and Ivan Kutelev

Can a clinic run a medical language model locally on a CPU? We ran **MedGemma 2 26B-A4B-it** with llama.cpp, then isolated one expensive operation for a Python experiment. The router selects eight experts for each token at each layer. A simple loop converts the same expert’s weights from BF16 to FP32 every time a token needs them. How much work can we avoid?

**Our fastest implementation grouped tokens by expert and used two workers.** A Numba loop converted each weight as it multiplied it, so it never built a complete FP32 copy. We timed the routed expert branch at five layers on identical inputs. The full model ran separately with the stock engine. We did not measure a change in end-to-end generation speed or clinical quality.

| Expert-branch speedup over serial NumPy | Apple M5 | Ryzen 5 5600U |
|---|---:|---:|
| Processing input, eight tokens per batch | 6.99× | 17.10× |
| Generating text, one token per step | 5.85× | 10.42× |

[Final report and controls](results/team/README.md) · [Experiment index](results/README.md) · [Verification](docs/VERIFICATION.md) · [Presentation guide](docs/TALK.md)

## Check the numbers without installing packages

Run this from the repository root with Python 3.11 or 3.12. It reads the two raw timing logs, recomputes eight speedups and checks them against [comparisons.csv](results/team/comparisons.csv). It needs no model, account or network access.

```bash
python results/team/verify.py
```

Read the rows marked `serial_direct` for the table above. The logs call input processing `prefill` and single-token steps `decode`. The `jit2` rows isolate the effect of removing the copy while keeping Numba and two workers fixed. For each CPU and phase we divide median times from five rounds on the same input and layer, then take the median of those 20 ratios.

![Speedups for five implementations against direct serial NumPy on each CPU](results/team/talk/impact.png)

## Run the code on a CPU

Use a virtual environment and a fresh output directory for each run. The small synthetic example exercises all three contributions without downloading model weights. Its timings depend heavily on overhead.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python bench.py --methods serial lru group combined a_cache b_group c_parallel --workers 2 --repeat 2 --out runs/quick-check
python report.py runs/quick-check
python plot.py runs/quick-check
```

Look for `DONE` after numerical validation, `summary.csv` for timings and full weight conversions, and `speedup.svg` for a comparison against serial. One optional test is skipped when Numba is absent.

### Compare the two Numba kernels

```bash
python -m pip install numba
python -m results.C.jit.check
python bench.py --methods serial group c_parallel jit_copy jit_fused --workers 2 --repeat 3 --out runs/kernels
python report.py runs/kernels
python plot.py runs/kernels
```

Compare `jit_copy` and `jit_fused`. The latter should report zero full expansions. It still reads and converts individual weights. Both use the same grouping and scheduling code. Each method gets a warm-up before measured rounds.

## Follow one token through the code

Start with [the input arrays and arithmetic](core.py) and [the serial loop](controls.py). The router has already selected the experts and their coefficients. Each implementation must return the same weighted sum in router order, within [FP32 tolerances](docs/VERIFICATION.md).

| Contributor | Question | Code and evidence |
|---|---|---|
| A · Nadezhda Kulakova | Which converted weights should stay in RAM between steps? | [Adaptive eviction](a_cache.py) · [Tests](tests/test_a.py) · [Study](results/A/README.md) |
| B · Savva Shitsle | Can several tokens use one conversion within a step? | [Grouping and scatter](b_group.py) · [Tests](tests/test_b.py) · [Study](results/B/README.md) |
| C · Ivan Kutelev | How should workers share groups? Can multiplication consume BF16 directly? | [Scheduling](c_parallel.py) · [Numba](results/C/jit/jit_kernel.py) · [Tests](tests/test_c.py) · [Study](results/C/README.md) |

## Reproduce the analysis or collect new data

- **Rebuild the tables and plots** from the archived measurements with the commands below. These scripts rewrite the derived files under `results/team/`. [Figure sources by slide](results/team/talk/README.md)
- **Measure a real layer** with [MedGemma access](docs/MEDGEMMA.md) and the [layer-zero protocol](docs/PROTOCOL.md). The [synthetic prompt translations](docs/PROTOCOL.md#english-translations-of-the-synthetic-prompts) explain the fixed Russian inputs.
- **Repeat the original five-layer timings** using the [recorded inputs and code revisions](results/team/benchmark/README.md). This requires the original traces and expert arrays, which are outside Git. The public logs support independent analysis of the reported results.

```bash
python -m pip install -r requirements.txt matplotlib
python results/team/analyze.py results/team
python results/team/analyze_patterns.py results/team
python results/team/talk/figures.py
```

**AI disclosure.** We used Codex for experiment design, code, tests, analysis and presentation preparation. We challenged its assumptions, revised the benchmarks and checked numerical results against independent references.
