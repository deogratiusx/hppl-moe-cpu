# B · When does grouping pay off?

**Savva · `study/group`** · [Git setup](../START.md)

Read the [protocol](../PROTOCOL.md). Rows assigned to one expert can share a single weight expansion. Sorting, copying rows and restoring their positions may offset the savings.

**Hypothesis.** Repeated assignments within a step predict the payoff from grouping better than batch size alone.

The target is the routed branch of [MedGemma 2 26B-A4B-it](../MEDGEMMA.md). The commands below assume prepared weights. Develop with `tiny` or use `--mode gemma` for the public Gemma 4 control. Label the model and predict the outcome on MedGemma 2 before the coordinator tests the merged code.

### Implementation and tests

1. In `b_group.py` flatten `ids`, stably sort the indices by expert ID and find group boundaries. Recover `(row, k)` with `divmod(index, K)`. Verify that every pair occurs exactly once.
2. Expand one expert into a single slot. Gather its input rows, call `project` and scatter each result to `partial[row, k]`. Try a vector product for singleton groups. Apply the original routing coefficients after restoring row order.
3. Select a path using only the current step. For example, skip sorting at B=1 or low reuse. Compute `R = B × K / U` with U distinct experts. Include dispatch time and compare against unconditional sorting on `dev`.
4. Test different orders of the same experts, different coefficients, unique IDs at B=1 and high reuse at B=8. Check numerical agreement and expect `sum(U)` expansions across steps for unconditional grouping.
5. Compare against `serial` and dictionary-based `group`. Separately profile index construction, row copies, expansion, projection and scatter. Plot time relative to `group` and speedup over `serial` across R. Examine fixed NumPy overhead when sorting loses.

```bash
python bench.py --mode medgemma --methods serial group b_group --batch 1 4 8 --repeat 3 --out runs/b1
python report.py runs/b1
```

Submit a PR using the [shared checklist](../../AGENTS.md). Predict when the new grouping plan pays off. Compute each row even if several rows have the same expert IDs.
