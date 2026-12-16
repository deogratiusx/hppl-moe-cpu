# B · Grouping experts on CPU

> Development study · Gemma 4 and synthetic grouping experiments. See the [five-layer MedGemma 2 results on M5 and Ryzen](../team/README.md) for the final comparison.

**Gemma 4 development control.** With eight different prompts, `b_group` sped up the layer-zero expert branch by 1.40× over `serial` in a nine-repeat check. With a shared prefix, the main three-repeat series yielded 2.92×. We saw no gain for one row or consistent advantage over dictionary grouping. These figures apply to the Gemma 4 branch only.

[Gemma 4 results, limitations and commands](gemma/README.md) · [Figure](gemma/grouping.png) · [Summary](gemma/summary.csv) · [12-position dev check](gemma/audit.json)

## Full-size synthetic weights

At B=8, the preliminary speedup over serial ranged from 1.43× to 2.84×. Our times were within 2% of dictionary grouping for all three workloads.

We used inputs, expert IDs and coefficients from the verified Gemma 4 `trace.npz` on `dev`. [full_shape.py](full_shape.py) generated 128 random BF16 experts with D=2816, H=704 and seed 9026. The serial reference used the same matrices. This checks execution at full dimensions. End-to-end model speed and answer quality remain outside the experiment.

Median milliseconds over six steps after one warm-up and three repeats. Compare methods within each run. The last column divides B’s time by dictionary time, so values below 100% favor B.

| Inputs | B | Expansions, serial → B | serial | group | b_group | Speedup over serial | Time relative to group |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 1 | 48 → 48 | 226.60 | 223.40 | 231.67 | 0.98× | 103.7% |
| mixed | 4 | 192 → 93 | 918.45 | 719.07 | 709.60 | 1.29× | 98.7% |
| mixed | 8 | 384 → 133 | 1904.17 | 1318.48 | 1331.14 | 1.43× | 101.0% |
| half | 8 | 384 → 104 | 2361.47 | 1318.46 | 1294.66 | 1.82× | 98.2% |
| shared | 8 | 384 → 48 | 2387.16 | 839.90 | 839.61 | 2.84× | 100.0% |

![Full-size timings against two controls](full_shape/grouping.png)

[All nine cases and ranges](full_shape/summary.csv) · [Measurements](full_shape/measurements.csv) · [Environment](full_shape/environment.json)

## Algorithm

We expected reuse to predict the benefit of grouping at fixed B. With K assignments per row and U unique experts per step, R = B × K / U. Across three eight-row workloads the ratio of total assignments to summed U rose from 2.89 to 3.69 to 8.00. Speedup also rose. Three workloads provide too few observations to rank predictors reliably.

[b_group.py](../../b_group.py) uses direct traversal for one row or R < 1.10. If all rows have identical ordered IDs, `project` takes the whole block directly. Every input vector is processed, including duplicates.

The general path uses stable sorting, run boundaries and `divmod`. The [first version](previous.py) gathered and scattered each group separately. The new one gathers once and scatters once by index. At B=8 two FP32 temporaries of 64 × 2816 total 1.375 MiB. One slot holds expanded weights for the current group. `reduce_slots` applies coefficients in the original order.

## Synthetic checks on tiny

We timed six steps in milliseconds with one warm-up and 15 repeats. At B=8 the B variants ran in the same session.

| Inputs | Dictionary | Initial version | Always sort | Final version | Speedup over serial |
|---|---:|---:|---:|---:|---:|
| mixed | 9.09 | 8.57 | 7.90 | 7.93 | 2.87× |
| half | 9.06 | 8.66 | 7.67 | 7.37 | 3.04× |
| shared | 5.53 | 5.05 | 4.77 | 4.61 | 4.80× |

[Figure](grouping.png) · [Summary](summary.csv) · [Measurements](measurements.csv) · [Environment](environment.json)

**Mixed results.** For `mixed` at B=8 on tiny, always sorting was slightly faster than adaptive dispatch. With full-size synthetic weights the new version was 0.8% slower than the first. Times ranged from 1218 to 1393 ms for `group` and 1217 to 1397 ms for `b_group`. B=1 saves zero expansions.

**Threshold.** A [separate probe](probe.csv) varied U at B=4 with 32 assignments per step. Times were close with one repeated assignment. With three repeats, R = 32/29 ≈ 1.103, and threshold dispatch reduced time from 20.03 to 19.12 ms relative to direct traversal with the same U calculation. We retained 1.10 as a heuristic. Selecting a threshold for medical weights requires testing those weights.

**Tiny profile.** On `tiny/mixed` with B=8, `project` took 9.51 ms, expansion 3.95 ms, dispatch and planning 0.44 ms, gather 0.08 ms, scatter 0.42 ms and weighting 0.28 ms. These medians come from a [separate instrumented run](profile.csv). Keep them separate from the main timings.

## Correctness

- [All 11 tests](tests.txt) passed, including hand arithmetic, different coefficients, strided inputs and a single slot.
- An [additional check](checks.json) covered 100 random cases and nine combinations across 12 dev positions at reduced dimensions. Both variants passed numerical and expansion-count checks in all 218 comparisons.
- All 945 tiny measurements and 135 full-size synthetic measurements passed. B’s maximum absolute deviations were 3.58 × 10⁻⁷ and 1.12 × 10⁻⁷ respectively. Both tolerances were 2 × 10⁻⁵.
- Branch `study/group`, base `91ea241d41d51ff271ab6dd3ee545573378bd16b`. macOS x86_64 exposed no CPU model name. The harness requested one BLAS thread, with the actual count unconfirmed. Python 3.12.4, NumPy 2.4.3, threadpoolctl 3.6.0, Matplotlib 3.10.8.

## Reproduce from the repository root

Install `requirements.txt` and Matplotlib for plots. Use fresh output directories. The second experiment needs about 2 GiB of extra RAM.

```bash
python -m unittest discover -v
python results/B/check_dev.py
python results/B/compare.py --mode tiny --out runs/b-tiny
python report.py runs/b-tiny
python results/B/plot_b.py runs/b-tiny
python results/B/profile_b.py > runs/b-tiny/profile.csv
python results/B/probe.py > runs/b-tiny/probe.csv
python results/B/full_shape.py --out runs/b-shape
python report.py runs/b-shape
python results/B/plot_b.py runs/b-shape
```

After [preparing MedGemma 2](../../docs/MEDGEMMA.md) on an authorized machine, run the following commands. Use `gemma` for a separate control after `python weights.py`.

```bash
python results/B/compare.py --mode medgemma --repeat 3 --out runs/b-med
python report.py runs/b-med
python results/B/plot_b.py runs/b-med
python results/B/profile_b.py --mode medgemma --repeat 3 > runs/b-med/profile.csv
```

**Prediction before the shared test.** On MedGemma 2 with mixed B=8 and R ≥ 2, we expect a speedup over serial and time within ±10% of group. One row should see little benefit. The coordinator runs the final test.

**Contributions.** Savva selected the grouping problem and requested implementation and validation. Codex prepared code, tests, execution, figures and analysis.
