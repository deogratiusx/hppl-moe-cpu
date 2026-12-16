# A · Which experts should stay in memory?

**Nadezhda · `study/cache`** · [Git setup](../START.md)

Read the [protocol](../PROTOCOL.md). You have a stream of integer IDs and a limited number of matrix slots. One expanded expert occupies 22.69 MiB in FP32. Should a new expert displace a popular one?

**Hypothesis.** One-off requests may evict useful entries under LRU. Tracking recency and frequency could save conversions, but bookkeeping also takes time.

The target is the routed branch of [MedGemma 2 26B-A4B-it](../MEDGEMMA.md). The commands below assume prepared weights. Develop with `tiny` or use `--mode gemma` for the public Gemma 4 control. Label the model and predict the outcome on MedGemma 2 before the coordinator tests the merged code.

### Implementation and tests

1. In `a_cache.py` follow the `serial` traversal by step, row and expert position. Call `project` once per assignment to isolate the effect of reuse.
2. Implement an alternative to LRU. For example, halve usage counts periodically. On a miss, use a free slot or evict the least frequent resident, breaking ties by recency. Reset the state on each call, tune the interval on `dev` and document tie handling.
3. Trace `1 2 1 3 1 2` with two slots by hand. LRU should miss four times. Compare outputs on `tiny` with four and eight slots, including two consecutive calls on the same Store.
4. Compare `serial lru a_cache` at 4, 8 and 16 slots with B=1 and 8 for `mixed` and `shared`. Profile separately. For ungrouped methods the hit rate is `1 − expanded / (steps × B × 8)`.
5. Plot hit rate and speedup over LRU against the same memory budget in MiB. Explain a case where a high hit rate yields little time savings.

```bash
python bench.py --mode medgemma --methods serial lru a_cache --slots 8 --batch 1 8 --workload mixed shared --repeat 3 --out runs/a8
python report.py runs/a8
```

Use a new directory for each slot count. Respect the supplied capacity and avoid extra expanded copies. Optionally estimate the minimum misses offline with Bélády’s algorithm. The live solver can use only current and past requests.

Submit a PR using the [shared checklist](../../AGENTS.md). Predict when the policy will win or lose against LRU and specify the cache size and workload.
