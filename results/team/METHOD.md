# What each comparison measures

All timings in the comparison tables cover the routed expert branch. Take the median of five repeats per configuration. Within each layer and prompt divide the control median by the candidate median. Report the median of these paired ratios. Savva’s plot also shows median absolute times across cases. The ratio of two such medians may differ from the median paired ratio. Variation across cases describes sensitivity to inputs and depth. Repeats of one input describe timing noise.

## Shared baseline

- The direct serial loop expands weights once per token–expert assignment and applies the same `project` as A, B and the NumPy control. In the archived run we timed the direct loop and used `controls.serial` with a different traversal as the numerical reference outside the timer.
- Eight FP32 slots form the upper budget. A method without a cache may use one. The expansion counter measures complete BF16 → FP32 copies. Peak RSS and physical DRAM traffic are separate quantities.
- Prefill batches contain eight adjacent positions from one prompt. Main decode replays one stream. The additional concurrent replay batches one step from each of four independent recorded traces. It excludes server queues and shared KV-cache behavior.

## A · Reusing weights between steps

Compare with the serial loop and Nadezhda’s direct LRU. The cache variants share traversal and capacity. For four streams, disabling the LRU switch gives the aging LFU control. Each prefill window exposes only two consecutive steps to a cache. Longer decode sequences exercise aging every four steps.

## B · Reusing weights within a step

Comparing serial with a dictionary measures grouping. Comparing the dictionary with Savva’s implementation isolates the grouping strategy. B uses stable sorting, a shortcut for identical routes and a direct loop for low reuse. We count each path. The four-stream experiment also forces sorting as a control. Dictionary grouping with LRU tests both reuse mechanisms together.

## C · Workers and multiplication

NumPy with one and two workers measures thread scaling. Two-worker NumPy and Numba with a full copy compare multiplication implementations at fixed conversion strategy. Compare full-copy and fused Numba with one worker and again with two. The schedule and assignment stay round-robin within each pair. The [cross-CPU study](../C/x86/README.md) covers wider scaling and scheduler selection.

## Scope

Timings span the routed branch from input to output on each machine. Platforms differ in architecture, memory, system software and BLAS. A and B reduce full expansion counts and C changes how conversion happens. Their effects overlap and cannot be multiplied. Stock engine generation rate and time to first text were measured separately.

We recorded 120 prefill batches, 480 single-stream steps and 120 four-stream batches. B sorted every prefill and four-stream batch and used the direct path for all 480 single-stream steps. A switched to LRU on 460 of 480 single-stream steps. Prefill and four-stream working sets always exceeded eight experts. [Path coverage by workload](route-coverage.csv)

A separate layer-zero comparison uses MedGemma dev positions 1–12. Eight shared-prefix prompts select exactly eight distinct experts per step, versus 14–28 for eight distinct prompts. This lets us compare LRU with aging LFU and the identical-route shortcut with stable sorting. Saved Transformers outputs serve as the reference.
