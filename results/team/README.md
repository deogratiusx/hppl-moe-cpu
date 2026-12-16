# MedGemma 2 · Five-layer CPU results

Our fastest implementation grouped tokens in a dictionary, assigned expert groups to two workers in round-robin order and converted BF16 weights inside the Numba multiplication loop. Each comparison below uses the same inputs and the same CPU. The first two rows measure the whole change to the expert branch. The last two isolate the cost of making a full FP32 copy.

| Control → fused Numba with two workers | Phase | Apple M5 | Ryzen 5 5600U |
|---|---|---:|---:|
| Direct serial NumPy | Input processing | 6.99× | 17.10× |
| Direct serial NumPy | Single-token steps | 5.85× | 10.42× |
| Numba with full copy, two workers | Input processing | 2.71× | 5.70× |
| Numba with full copy, two workers | Single-token steps | 4.33× | 7.56× |

Run `python results/team/verify.py` from the repository root to recompute these values with the standard library. The [calculation](verify.py) uses the median of five rounds per method in each layer–prompt pair, divides the control time by the candidate time and takes the median of 20 paired ratios. [Raw M5](m5-raw.csv) · [Raw Ryzen](ryzen-raw.csv) · [All comparisons](comparisons.csv) · [Timing boundaries](METHOD.md)

## Full-model baseline

We used stock llama.cpp on the Ryzen with IQ2_M GGUF weights. The engine produced the input vectors, selected expert IDs and coefficients for the separate replay. We kept the engine unchanged, so the ratios above cannot be applied to these [full-model measurements](talk/full-model.csv).

| Input length | Time to first visible text | Generation speed |
|---:|---:|---:|
| 501 tokens | 8.86 s | 12.54 tokens/s |
| 4,096 tokens | 81.53 s | 9.94 tokens/s |

Each value is the median of three runs. All prompts are synthetic. Clinical accuracy was outside the experiment.

## Savva · Three implementations

Input processing times are medians across 20 layer–prompt combinations. Each combination uses the median of five repeats and covers three windows from one prompt, 48 tokens in total.

| Implementation | M5, ms | Ryzen, ms | Full expansions over 20 cases |
|---|---:|---:|---:|
| Direct serial loop | 378.1 | 1707.2 | 7680 |
| Dictionary grouping | 213.6 | 1043.4 | 3037 |
| Savva’s method | 213.0 | 1043.7 | 3037 |

In paired comparisons Savva’s method delivered **1.71× on M5 and 1.66× on Ryzen** over direct traversal, winning 100 of 100 repeats on each CPU. The dictionary gave 1.66× and 1.65× respectively. Against the dictionary Savva’s ratios were 0.998× and 1.002×. Single-stream decoding medians were almost equal across all three. With four concurrent streams, Savva’s method gave 1.29× and 1.30× over direct traversal. Grouping reduced full expansions from 3,840 to 2,027 across five layers for that batch.

![Absolute times for three methods on both machines](savva-prefill.png)

The panels use different time scales. [Expansion counts](savva-prefill-expansions.png)

## Nadezhda and Ivan · Matched controls

Each cell reports the median of paired time ratios within the same layer, prompt and machine. Decode columns cover one stream. We report the four-stream experiment separately.

| Change | M5 input | Ryzen input | M5 decode | Ryzen decode |
|---|---:|---:|---:|---:|
| A · Direct LRU → adaptive cache | 1.09× | 1.11× | 1.01× | 1.00× |
| C · NumPy, one worker → two | 1.21× | 1.45× | 1.10× | 1.45× |
| C · Two workers, NumPy with copy → Numba with copy | 1.24× | 1.24× | 1.16× | 0.95× |
| C · Two workers, Numba with copy → fused Numba | 2.71× | 5.70× | 4.33× | 7.56× |

**A.** Adaptive reduced input expansions from 4,764 with direct LRU to 4,225. It won 73 of 100 matched rounds on Mac and 100 of 100 on Ryzen. Both policies performed 2,372 expansions in single-stream decode. In four-stream batches A cut expansions from 2,141 to 1,852 and achieved 1.09× and 1.15× over direct LRU.

**C.** Two workers helped both NumPy and the fused kernel. With a full copy, replacing NumPy with Numba yielded 0.95–1.24× across CPUs and phases. Eliminating the full temporary matrix with two workers gave 2.71–7.56× and won all 200 pairs per machine. With one worker fusion gave 2.50× and 5.04× during input processing, 4.01× and 7.18× during decode. These timings cover the expert branch. Measuring end-to-end effects requires integrating the kernel into the engine.

![Paired speedups for A, B and C with ranges across prompts and layers](team-controls.png)

Dictionary grouping plus LRU took about 5% longer than the dictionary alone during input processing. In single-stream decode, LRU gave 1.12× on Mac and 1.22× on Ryzen over the dictionary alone. The gains depend on the phase and execution path. Multiplying the three effects would double-count overlapping work.

## Shared-prefix check

Both machines replayed the same 12 MedGemma layer-zero dev steps for eight distinct texts and eight with identical routes. All 60 timings per machine passed comparison with saved Transformers outputs. Maximum absolute error was at most 7.16×10⁻⁷. [Timings and counters](patterns-summary.csv)

- For distinct texts, Nadezhda’s policy cut expansions from 470 to 342 relative to direct LRU, giving 1.21× on Mac and 1.29× on Ryzen. Aging LFU also performed 342 expansions. The working set exceeded eight slots on these steps and the switch to LRU stayed off.
- With a shared prefix, switching reduced the count from 293 with aging LFU to 71 with the adaptive policy. Mac time fell from 429 to 292 ms and Ryzen time from 1,873 to 1,086 ms. Direct LRU also performed 71 expansions. The two workloads favor different policies.
- Savva’s identical-route shortcut ran on all 12 shared-prefix steps. The shortcut, unconditional sorting and dictionary grouping each performed 96 expansions. The shortcut took 785 versus 799 ms for unconditional sorting on Ryzen and 140 versus 138 ms on Mac. Its benefit varied between machines. This sample contained no multi-row batches near the 1.10 reuse threshold.

## Verification and reproduction

[Mac log](m5-raw.csv) · [Ryzen log](ryzen-raw.csv) · [Paired comparisons](comparisons.csv) · [Cell medians and counters](cell-medians.csv) · [Mac inputs and environment](m5-environment.json) · [Ryzen inputs and environment](ryzen-environment.json)

Both machines completed all 2,575 measurements. We checked inputs, SHA-256 hashes of weights and scripts, and 2,575 matched counter pairs. Maximum absolute errors against serial NumPy were at most 7.16×10⁻⁶ on M5 and 1.67×10⁻⁶ on Ryzen. We checked AC power before each run and after each layer. Mac used Python 3.12.14 and Accelerate with one vecLib thread requested. Ryzen used Python 3.14.4 and single-thread OpenBLAS. Both used NumPy 2.5.4 and Numba 0.68.1. All ratios use local controls.

[Comparison protocol](METHOD.md) · [Reproduction guide](benchmark/README.md) · [12-minute talk](../../docs/TALK.md)

The shared benchmark replays routes and activations captured from four synthetic prompts during full MedGemma 2 26B-A4B-it IQ2_M inference. It times original BF16 expert matrices at layers 0, 7, 14, 22 and 29. Both machines use the same weights, gates and inputs. Prefill batches contain eight adjacent tokens from one text. Each prompt contributes three 16-token windows. Single-stream decode covers 24 consecutive steps. The additional four-stream run batches matching step numbers across prompts.

Each timing includes preparation, computation and assembly of the routed output. We used five repeats after warm-up and an eight-slot FP32 budget. Numerical checks against the serial reference with `atol=rtol=2e-5` ran outside the timer. The shared-prefix experiment used the saved Transformers output. [Log of 21 tests on the original implementations](tests.txt)

Code snapshots were A `9ad7d67`, B `db27820` and C `1a39ff9`. Codex prepared additional controls, the common run, data checks and plots.

[Arithmetic and reproducibility checks](../../docs/VERIFICATION.md) · [Independent Transformers checks at five layers](benchmark/transformers-check.csv).
