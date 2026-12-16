# C · When do extra cores stop helping?

**Ivan · `study/threads`** · [Git setup](../START.md)

Read the [protocol](../PROTOCOL.md). Expert groups can run independently within each step. They have different row counts and share memory bandwidth.

**Hypothesis.** On small batches, balancing by group size may cost more than cyclic assignment because weight expansion and thread dispatch have fixed costs. Throughput may plateau as worker count grows.

The target is the routed branch of [MedGemma 2 26B-A4B-it](../MEDGEMMA.md). The commands below assume prepared weights. Develop with `tiny` or use `--mode gemma` for the public Gemma 4 control. Label the model and predict the outcome on MedGemma 2 before the coordinator tests the merged code.

### Implementation and tests

1. Build `c_parallel.py` using the dictionary in `controls.py` independently of B. Compare round-robin with your scheduler. Estimate group cost as `a + b × rows` from expansion and multiplication times for one and eight rows on `dev`. Document the fit. Assign groups in descending cost order to the least loaded worker.
2. Create one `ThreadPoolExecutor` per `solve`. Send one batch per worker. Job j owns slot j. Limit workers to available slots and execute a single batch directly. Request one BLAS thread. Python scheduling contends for the GIL while large NumPy operations can overlap.
3. Assign one writer to each `partial[row, k]`. Wait for all `future.result()` calls before `reduce_slots` and the next step. Keep buffers private to each job. Repeat `tiny` ten times at different worker counts and match the expansion count of `group`.
4. Support `MOE_WORKERS` values 1, 2 and 4 individually and `MOE_SCHEDULE` values `round_robin` and `balanced`. Select defaults on `dev`, report them in the PR and describe core and quota limits. Four workers may exceed the Colab CPU quota.
5. Measure speedup `T1/Tp` and efficiency `T1/(p × Tp)`. Plot both policies and worker time dispersion by step. Estimate Amdahl’s bound using the measured serial fraction. Discuss how parallel costs change with concurrency. Establishing memory saturation requires extra measurements.

```bash
MOE_WORKERS=2 MOE_SCHEDULE=balanced python bench.py --mode medgemma --methods group c_parallel --workload mixed shared --batch 1 8 --repeat 3 --out runs/c-balanced-2
python report.py runs/c-balanced-2
```

Submit a PR using the [shared checklist](../../AGENTS.md). Predict the worker count where scaling flattens. Record task timings outside the final run and keep environment metadata with each dataset.
