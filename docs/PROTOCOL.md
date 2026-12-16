# Shared layer-zero benchmark

Use [MedGemma 2 26B-A4B-it](MEDGEMMA.md) in `--mode medgemma` for the primary experiment. Develop on `tiny` or the public Gemma 4 control (`--mode gemma`) and label each run. The coordinator evaluates all methods on MedGemma 2. Keep credentials private.

## Computation

At each step, take one precomputed vector from each of B sequences. For row i the router has selected eight expert IDs and their coefficients. Compute the weighted sum of eight output vectors. Process steps in order. Only weights held within the slot budget can survive between steps. Future assignments become available at the next step.

For example, tokens 0 and 1 might both select expert 7. The serial loop below expands its weights twice. Grouping expands them once, processes the two rows together and writes each result back to its original position. The final reduction stays the same.

```python
import numpy as np
from core import project, reduce_slots

def solve(case, store):
    output = np.empty_like(case.x)
    for t, (x, ids, gates) in enumerate(case):
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        for row, assignments in enumerate(ids):
            for k, expert in enumerate(assignments):
                weights = store.unpack(int(expert), 0)
                partial[row, k] = project(x[row], weights)
        output[t] = reduce_slots(partial, gates)
    return output
```

See [controls.py](../controls.py) for working examples and [core.py](../core.py) for data structures and operations.

| Object | Contract |
|---|---|
| `case.x` | FP32, shape `[steps, B, D]` with D=2816 for both real models and 128 for `tiny` |
| `case.ids` and `case.gates` | Shape `[steps, B, 8]`. Coefficients already include expert scaling. Preserve them exactly. |
| `store.capacity` | Slot budget across all workers. Each `solve` starts with an empty resident map. |
| `store.unpack(e, j)` | Expand BF16 bits into FP32 slot j, increment its counter and return both matrices. |
| `store.view(j)` | Return views of the current slot. Overwriting the slot changes the referenced data. |
| `project(x, w)` | Compute two projections, tanh-approximated GELU, elementwise multiplication and the output projection for a vector or block. |
| `reduce_slots(partial, gates)` | Sum weighted outputs in router order. Return the same shape and dtype as `case.x`. |

Treat inputs as read-only. Compute all eight assignments for each row, including repeated rows. Do not cache completed outputs, read answers from the reference or allocate another bank of expanded weights. Include planning, row copies, pool creation and synchronization in elapsed time.

## Input preparation

- For [MedGemma 2 weights](https://huggingface.co/google/medgemma-2-26B-A4B-it/tree/7b3cfd24a9016d61812993108993b225c840f38e), [prepare_medgemma.py](../prepare_medgemma.py) reads selected safetensors ranges, computes routes and reference outputs and saves them with the matrices and SHA-256 hashes under `cache/medgemma/<revision>/`. The hashes detect changes between runs. Keep model weights outside Git.
- [make_trace.py](../make_trace.py) uses eight fictional Russian prompts and eight variants with a shared instruction. Each contains BOS and 31 tokens. Embeddings, causal attention, a residual connection, normalization and routing yield 512 input positions. The `trace.npz` archive stores expert inputs, expert IDs, coefficients and token IDs. This benchmark replays positions from the input text.
- [make_oracle.py](../make_oracle.py) computes `oracle.npz` with [Transformers Gemma4TextExperts](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) in eager mode. For each sequence it loads only the selected experts and remaps indices. The shared dense MLP, subsequent normalization and residual addition sit outside the timer.
- The Gemma 4 control uses `weights.py` and the arrays at the repository root. To regenerate them in a separate clone after downloading the weights, run `python make_trace.py` and `python make_oracle.py`. These commands overwrite local arrays. The pilot used Python 3.12.14, NumPy 2.5.4, CPU torch 2.14.1, transformers 5.20.2 and tokenizers 0.23.3. Check IDs and numerical deviations on other platforms. Use the original Git checksums for the controlled Gemma 4 comparison.

## Three workloads

| Name | Batch composition |
|---|---|
| `mixed` | Different opening text |
| `half` | Alternate the original prompts with prompts containing a shared instruction |
| `shared` | A common instruction precedes different prompts. Positions 1–23 match, then the sequences diverge. |

`dev` covers positions 1–12 and `test` covers held-out positions 17–28 in the same documents. Measure actual reuse at each step. For B=1, `mixed` and `half` coincide. Early `shared` steps are an extreme case. Production systems can handle common prefixes separately, so the gains may differ on general traffic.

## Controls and timing

| Method | Group by expert within a step | LRU for expanded weights |
|---|---|---|
| `serial` | No | No |
| `lru` | No | Yes |
| `group` | Yes | No |
| `combined` | Yes | Yes |

In the integrated version, `serial` and `lru` visit assignments in the same order. The original pilot used its own recorded revisions. Compare `Tserial/Tlru` with `Tgroup/Tcombined` on identical batches to measure how grouping affects the benefit of caching.

- [bench.py](../bench.py) requests one internal BLAS thread before importing NumPy. Check `environment.json`. An empty BLAS list means the actual thread count is unconfirmed. Keep other heavy workloads idle.
- Warm up each method once, then shuffle the method order for every repeat. Clear the software cache on each call and leave the OS file cache intact. Exclude file preparation, trace loading and validation from timing.
- Check shape, dtype, finite values and `abs(y − ref) ≤ 2e−5 + 2e−5 × abs(ref)` for each element. The reference is `serial` for `tiny` and Transformers with the corresponding weights for each real model. This checks numerical agreement on the test inputs.
- `measurements.csv` records wall time, process CPU time, full expansions, error and peak RSS. RSS reflects memory mappings and earlier methods. Use separate processes to compare peaks. The FP32 slot budget measures allocated buffer space separately.
- Each expert has `3 × 2816 × 704` parameters occupying 11.34 MiB in BF16 or 22.69 MiB in FP32. Eight FP32 slots use 181.5 MiB. For X expansions, logical reads and writes total `X × 3 × 2816 × 704 × 6` bytes during conversion. Hardware cache hits and physical DRAM traffic require separate measurements.
- To profile, run `python -m cProfile -o runs/profile.prof bench.py --mode medgemma --methods group --batch 8 --workload mixed --out runs/profile1` and inspect `python -m pstats runs/profile.prof`. Separate loading and validation from `solve`. Time threaded tasks inside the workers as well.

## Team methods in the public benchmark

Add any of these to `--methods` alongside the four controls. Always include `serial` when generating a speedup plot. For a synthetic run omit `--mode` or pass `--mode tiny`.

| Method | What changes | Closest control |
|---|---|---|
| [a_cache](../a_cache.py) | Switch between recency and aging frequency using the previous working set | `lru` |
| [b_group](../b_group.py) | Sort assignments by expert and restore their positions, with shortcuts for repeated routes and low reuse | `group` |
| [c_parallel](../c_parallel.py) | Distribute expert groups among workers, using NumPy for products | `group` and the same method with one worker |
| [jit_copy](../results/C/jit/jit_kernel.py) | Use compiled Numba loops on expanded FP32 matrices | `c_parallel` with the same worker count |
| [jit_fused](../results/C/jit/jit_kernel.py) | Convert BF16 values inside the compiled loop | `jit_copy` with the same worker count |

Set `--workers 2` for the two-worker comparison. The limit defaults to `MOE_WORKERS` or eight and is capped by the slot count. The default schedule is round-robin. The optional `MOE_SCHEDULE` environment variable selects `round_robin`, `balanced` or `adaptive`. The two Numba methods require `python -m pip install numba`. Compilation happens during warm-up. Both paths use the same worker and share the slot budget. The fused path bypasses the allocated FP32 buffers, so zero full expansions does not imply zero memory traffic.

The [five-layer archive](../results/team/benchmark/README.md) used a separate timing harness. Its names `jit2` and `jit_fused2` denote the copy and fused variants with two workers. Its timed `serial_direct` is a direct loop. The original `controls.serial` provided the independent traversal for verification.

## Held-out MedGemma 2 comparison on layer zero

Use a single machine for the entire comparison. This seven-method run reproduces the design of the [held-out test](../results/team/held-out/README.md). It predates the two Numba entries in the public benchmark. After an interruption restart the full run in a fresh directory.

For local execution, [set up the environment and model access](MEDGEMMA.md) first.

```bash
python -m unittest discover
python prepare_medgemma.py
python bench.py --workers 2 --mode medgemma --split test --steps 12 --repeat 7 --batch 1 4 8 --slots 8 --methods serial lru group combined a_cache b_group c_parallel --out runs/final-medgemma
python report.py runs/final-medgemma
python plot.py runs/final-medgemma
```

Confirm `model.repo` in `environment.json` equals `google/medgemma-2-26B-A4B-it`. Check for `DONE`, 441 measurements and 63 summary rows. Keep the CSVs, environment metadata and plot together in the run directory. Compare medians and repeat ranges. In `summary.csv`, `vs_serial` divides median serial time by median candidate time. `vs_best` uses the fastest of four controls in the same cell. A value above 1 indicates a speedup. Treat small differences with wide ranges cautiously.

On separate machines run all four controls alongside each method. Report local ratios and work counts in separate CPU panels. Processor frequency and core count cannot normalize away memory, cache and BLAS differences.

**Research question.** When do cached weights, grouped multiplication and threads pay off? Use expansion counts, distinct expert counts and profiles. Estimating the effect on full inference requires measuring the fraction of total runtime spent in this branch.

[Held-out Mac run](../results/team/held-out/README.md) · [Five-layer replay on Mac and Ryzen](../results/team/README.md)

## English translations of the synthetic prompts

The [input generator](../make_trace.py) uses the original Russian wording because tokenization affects expert selection. These translations are for review. The first eight inputs append the common ending to each item. The next eight also prepend the common instruction.

1. Yesterday, while walking uphill, I felt discomfort in my chest. It went away when I stopped.
2. When I booked the consultation, I was asked to bring previous reports and a list of questions for the specialist.
3. The record gives only the time of the first visit. The length of an episode still needs clarification.
4. The reception desk asked whether an appointment before lunch or in the afternoon would be more convenient.
5. I selected the wrong duration on the questionnaire and would like to correct it before submitting.
6. Mark what the patient has already described in their own words and which questions should remain open.
7. The previous discharge summary was left at home, so the date of the examination was left blank for now.
8. List the completed sections of the document and flag any rows that lack an answer.

**Common instruction.** Review a short pre-visit note. Return only information explicitly stated in the text.

**Common ending.** Keep the original wording and mark only explicitly stated facts. Leave missing values blank.
