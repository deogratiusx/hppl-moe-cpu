# Experiment index

Start with the [final comparison](team/README.md). Only compare methods timed on the same host, inputs and model. The personal studies below used different machines, positions and controls.

| Question | Evidence | What was timed |
|---|---|---|
| Which optimization helped on both CPUs? | [Final comparison](team/README.md) · [Method](team/METHOD.md) · [Raw M5](team/m5-raw.csv) · [Raw Ryzen](team/ryzen-raw.csv) | MedGemma 2 routed branch at layers 0, 7, 14, 22 and 29 |
| Does the code agree with an independent implementation? | [Ten Transformers checks](team/benchmark/transformers-check.csv) · [Held-out positions](team/held-out/README.md) | Five depths for the reference check, layer 0 for 441 held-out measurements |
| Does a common prefix change reuse? | [Shared-prefix check](team/README.md#shared-prefix-check) · [Counts and timings](team/patterns-summary.csv) | MedGemma 2 layer 0 with eight distinct or matching routes |
| How long does a user wait? | [Stock engine measurements](team/talk/full-model.csv) | Full MedGemma 2 in llama.cpp on Ryzen, without our Python kernels |
| How were the slides made? | [Slide-by-slide sources](team/talk/README.md) · [Presentation guide](../docs/TALK.md) | Figures derived from the runs identified for each slide |

## Development studies

- [A · Cache policy](A/README.md) explores the FP32 slot budget and eviction on Gemma 4, Apple M4.
- [B · Grouping](B/README.md) compares assignment order on synthetic weights and [Gemma 4](B/gemma/README.md).
- [C · CPU workers](C/README.md) covers [memory and scheduling](C/diagnostics/README.md), [Numba and C++ on M5](C/jit/README.md) and [Colab Xeon](C/x86/README.md).
- The original four-control pilots used [Gemma 4](pilot/summary.csv) and [MedGemma 2](pilot/medgemma/summary.csv). Their manifests retain the original output paths and revisions.

[Run the public examples](../README.md#run-the-code-on-a-cpu) · [Check the arithmetic](../docs/VERIFICATION.md)
