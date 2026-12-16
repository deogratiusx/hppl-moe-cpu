# High Performance Python Lab · MedGemma on CPU

**12 minutes to present and 3 minutes for questions.** How many times does a CPU need to prepare one expert’s weights to process all the tokens assigned to it?

| Time | Speaker | Slides and points to cover |
|---|---|---|
| 0:00–0:25 | Ivan | 1. Introduce the research question and disclose AI use. |
| 0:25–1:05 | Ivan | 2. Explain the pilot, data requirements and local CPU deployment. |
| 1:05–1:55 | Ivan | 3–4. Compare [CPU and GPU](../results/team/talk/processors.png). Trace one token through the [MoE layer](../results/team/talk/expert-path.png) and show where timing starts and stops. |
| 1:55–2:20 | Ivan | 5. How do existing engines reduce work? Connect grouping, weight reuse and threading with the course. |
| 2:20–2:45 | Ivan | 6. [Three parallel studies](../results/team/talk/teamwork.png). Everyone chose a hypothesis and tested it locally. A shared interface let Ivan rerun all implementations on two machines. |
| 2:45–3:45 | Ivan | 7–8. Explain CPU selection and the purpose of full-model inference and expert replay. |
| 3:45–4:15 | Ivan | 9. In the [M5 profile](../results/team/talk/profile.csv) serial time includes unpack. Why are the same weights expanded repeatedly? |
| 4:15–5:25 | Savva | 10–11. Follow [two tokens through E7](../results/team/talk/group-example.png) and explain scatter. Compare [three methods](../results/team/talk/grouping.png). Why are dictionary and sorting times similar? What if E7 returns on the next step? |
| 5:25–6:35 | Nadezhda | 12–13. Which expert leaves the [two-slot cache](../results/team/talk/eviction.png)? Compare different prompts and a shared prefix with [eight slots](../results/team/patterns-summary.csv). Report the five-layer comparison against LRU separately. |
| 6:35–7:40 | Ivan | 14–15. Compare [three schedulers](../results/C/diagnostics/README.md) for [independent groups](../results/team/talk/workers.png) and distinguish elapsed time from CPU time. Show how the [Numba loop](../results/team/talk/fusion.png) consumes each weight immediately after conversion. |
| 7:40–8:45 | Ivan | 16–17. Vary [worker count](../results/team/talk/scaling.png) within each kernel, then use two workers to [compare both kernels](../results/team/talk/speedups.png) at five depths. |
| 8:45–9:30 | Team | 18. Savva works through the [example](../tests/test_verification.py), Nadezhda explains work counts and Ivan covers the Transformers comparison. |
| 9:30–10:05 | Ivan | 19. What does adding LRU to dictionary grouping achieve in each phase? |
| 10:05–10:55 | Ivan | 20. [Compare five implementations](../results/team/talk/impact.png) with the same direct loop on each machine. |
| 10:55–11:40 | Ivan | 21. Report the expert speedup and [stock full-model timings](../results/team/talk/full-model.csv). Allow 20 seconds for transitions. |

[Rebuild the figures](../results/team/talk/README.md) · [Results and raw data](../results/team/README.md) · [Verification](VERIFICATION.md)

## Sources for slide 5

- [llama.cpp](https://github.com/ggml-org/llama.cpp) supports quantized weights. Its [CPU implementation at b13358](https://github.com/ggml-org/llama.cpp/blob/b13358/ggml/src/ggml-cpu/ggml-cpu.c#L1834-L1865) groups rows by weight matrix. Savva studied dictionary grouping and stable sorting.
- [Colibri](https://github.com/JustVugg/colibri) places experts in different memory tiers according to usage frequency. This illustrates the cost of loading rarely used weights.
- [Xue et al., MoE-Infinity, 2024](https://arxiv.org/abs/2401.14361) investigate expert caching and prefetching on GPU. Nadezhda studied reuse of expanded matrices in RAM to avoid repeated BF16-to-FP32 conversion.
- [OpenVINO documentation](https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device/performance-hint-and-thread-scheduling.html) describes thread counts and core placement. Ivan measured thread scaling and fused weight conversion with multiplication in Numba.

We ran the complete model in llama.cpp. Colibri, OpenVINO and MoE-Infinity provided examples of engineering techniques. The speedups compare our Python implementations with their controls.

## Explaining the team result

Slide 19 adds LRU to dictionary grouping. We evaluated Savva’s stable sort and Nadezhda’s adaptive policy separately. During input processing the cache saved 48 of 3,037 full copies but increased time by about 5%. During single-stream decode it saved 1,468 of 3,840 copies, giving 1.12× on M5 and 1.22× on Ryzen. Counts cover 20 layer–prompt cases per machine, counting each case once across repeated rounds.

On slide 20 the fastest configuration uses dictionary grouping, two workers and conversion inside the multiplication loop. This eliminates the complete FP32 copy that the cache would retain. We tested the three custom modules separately. The reported gain comes from direct comparison with `serial_direct`. Multiplying individual effects would count some work twice.

| Workload | M5 | Ryzen |
|---|---:|---:|
| Input processing | 6.99× | 17.10× |
| Single-token generation steps | 5.85× | 10.42× |

Full inference includes other operations. llama.cpp uses a different weight format and its own optimizations. Measuring a change in tokens per second requires integrating a compatible change and repeating the full run with identical inputs and settings.

## First slide and grading criteria

**AI disclosure.** “Codex helped design experiments, write code and tests, analyse data and prepare slides. We repeatedly challenged its assumptions, revised our benchmarks and checked results independently. AI generated the cover art.”

**A · Nadezhda.** Weight retention policy, expansion counts and latency. Her report records the checks on her MacBook and the scope of the archived evidence. [Report A](../results/A/README.md)

**B · Savva.** Savva selected the grouping problem. His report credits Codex with implementation, tests, execution, plots and analysis. Explain the algorithm, numerical validation and closest control. [Report B](../results/B/README.md)

**C · Ivan.** CPU scheduling, memory diagnostics and measurement of two BF16 paths. Credit Codex for help with implementation, automated checks and analysis. [Report C](../results/C/jit/README.md)

| Criterion | Evidence |
|---|---|
| Originality · 3 | Three changes and matched controls. A changes eviction, B builds a grouping plan and inverse permutation, C eliminates a full temporary matrix. |
| AI transparency · 3 | First-slide disclosure, hand calculation, independent reference and each contributor’s explanation. |
| Results analysis · 2 | Expansion counts, medians and ranges, worker counts, platform conditions and the observed near-tie between sorting and dictionary grouping. |
| Presentation and teamwork · 2 | Each speaker explains one mechanism within the allocated time. In-person attendance is assessed on presentation day. |

## Questions for the three-minute discussion

- **Nadezhda.** How do FP32 slots in RAM differ from CPU hardware caches? Why does 293 → 71 refer to aging LFU while 1.09× and 1.11× refer to LRU? Why are the gains smaller in single-stream generation?
- **Savva.** What does each plan entry contain? How does `(row, k)` recover the correct coefficient? How many expansions should the direct and dictionary methods perform? Why were sorting and dictionary times close?
- **Ivan.** Which parts run concurrently? Who writes each slot and who reduces the results? How did we control BLAS threads? Why do scaling and fusion require different pairs? What else contributes to end-to-end tokens per second?
- **Team.** How did we verify the code? Start with [VERIFICATION.md](VERIFICATION.md) and have each contributor explain one completed test. Distinguish potential checks from those actually run.

One team member submits a publicly accessible code link through the LMS. The materials can be checked locally. Each contributor should confirm the first-slide AI disclosure.
