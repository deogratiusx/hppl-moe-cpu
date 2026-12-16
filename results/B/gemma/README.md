# Gemma 4 · Expert grouping on CPU

**Grouping sped up the layer-zero expert branch by 1.40× over serial on eight distinct prompts.** In this nine-repeat confirmation our version took 1.2% longer than dictionary grouping. With eight prompts sharing a prefix the main series reached 2.92× over serial.

We used `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, real BF16 weights for 128 layer-zero experts and vectors, assignments and coefficients from `trace.npz`. We compared outputs to Transformers in `oracle.npz` and verified all four SHA-256 checksums. The timer excludes other layers, attention and generation. This Gemma 4 control preceded the coordinator’s MedGemma 2 run.

## Main run

B is the number of simultaneous texts. Each row has eight assignments. `mixed` uses different openings, `half` alternates original and shared-instruction prompts, and `shared` uses the same opening throughout. All measured positions coincide in `shared`, favoring grouping.

Median milliseconds for six `dev` positions, one warm-up and three shuffled repeats. Negative Δ means less time than the dictionary. The best control has the lowest median among `serial`, `lru`, `group` and `combined`. The last combines dictionary grouping and caching.

| Inputs | B | R | Expansions, serial → b_group | serial | group | b_group | Speedup over serial | Δ vs group | Best control, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mixed | 1 | 1.00 | 48 → 48 | 223.2 | 232.6 | 239.4 | 0.93× | +3.0% | combined · 181.7 |
| half | 1 | 1.00 | 48 → 48 | 346.7 | 343.1 | 347.4 | 1.00× | +1.3% | combined · 285.4 |
| shared | 1 | 1.00 | 48 → 48 | 489.5 | 488.4 | 488.4 | 1.00× | ≈0.0% | combined · 395.5 |
| mixed | 4 | 2.06 | 192 → 93 | 1033.7 | 702.7 | 721.4 | 1.43× | +2.7% | lru · 643.1 |
| half | 4 | 2.26 | 192 → 85 | 1621.1 | 1533.6 | 1498.0 | 1.08× | −2.3% | lru · 1312.2 |
| shared | 4 | 4.00 | 192 → 48 | 1957.7 | 1303.2 | 1298.6 | 1.51× | −0.4% | lru · 918.8 |
| mixed | 8 | 2.89 | 384 → 133 | 2403.7 | 1554.7 | 1312.5 | 1.83× | −15.6% | combined · 1342.1 |
| half | 8 | 3.69 | 384 → 104 | 4619.0 | 2408.8 | 2483.4 | 1.86× | +3.1% | combined · 2390.3 |
| shared | 8 | 8.00 | 384 → 48 | 3120.1 | 1126.0 | 1067.4 | 2.92× | −5.2% | combined · 1049.4 |

R divides total assignments by the sum of distinct experts per step. At B=8 on `mixed` we saved 251 of 384 expansions while processing every assignment. At B=1 expansion counts stayed constant. At B=4 ranking by R differs from ranking by speedup. R describes potential conversion savings, while timing depends on other factors too.

![Gemma 4 timings against serial and dictionary grouping](grouping.png)

**Implementation comparison.** At B=8 our range overlapped the dictionary range in every workload. For distinct prompts the ranges were 1266–1460 and 1201–1583 ms respectively. The previous version took 1248 ms and unconditional sorting 1354 ms. With shared prefixes, `combined` beat `b_group` in all three trials. Sorting showed no consistent advantage over the dictionary.

**Variation.** At B=1, `mixed` and `half` used identical input. The `serial` time changed from 223 to 347 ms. Compare within each row. Machine load and CPU frequency changes were unmeasured.

[189 measurements](measurements.csv) · [63 medians and ranges](summary.csv) · [Environment and hashes](environment.json)

## Confirmation with distinct prompts

The largest initial dictionary gap occurred on `mixed` at B=8. We repeated the six positions in a fresh process with identical weights and code. Each of four controls and `b_group` ran once for warm-up and nine times for measurement. We kept both series separate.

| Method | Median, ms | Min–max, ms | Expansions | Speedup over serial |
|---|---:|---:|---:|---:|
| serial | 2319.3 | 2169–3982 | 384 | 1.00× |
| lru | 1736.5 | 1690–3113 | 239 | 1.34× |
| group | 1641.3 | 1597–3111 | 133 | 1.41× |
| combined | 1615.9 | 1597–3974 | 130 | 1.44× |
| b_group | 1660.4 | 1578–3066 | 133 | 1.40× |

**Repeatability.** In all nine rounds `b_group` beat serial with a median time reduction of 28.4%. It beat the dictionary in only three rounds. The initial 15.6% saving disappeared. Median time was 1.2% above `group` and 2.8% above `combined`. Several methods slowed down in the last three rounds. We retained every round.

[45 measurements](mixed8/measurements.csv) · [Summary](mixed8/summary.csv) · [Environment](mixed8/environment.json) · [Audit](mixed8/audit.json)

## Profile and correctness

In a [separate profile](profile.csv) of `mixed` at B=8, matrix operations and activation took 1328.80 ms, weight expansion 626.97 ms, dispatch and index preparation 0.70 ms, gather 0.52 ms, scatter 2.85 ms and weighting 1.84 ms. Computation and expansion account for about 99.7% of the sum of stage medians. These timings belong to a separate run.

- [All 11 tests](tests.txt) passed. Each measurement checked shape, FP32 type, finiteness and per-element error within `2e-5 + 2e-5 × abs(ref)`.
- The [audit](audit.json) recomputed medians and expected expansion counts from routes. In all nine workloads `b_group` also ran 12 `dev` positions with a single 22.69 MiB FP32 slot. Maximum absolute error was 2.3842 × 10⁻⁶. All methods received eight slots for comparative timings.
- macOS x86_64, Python 3.12.4, NumPy 2.4.3. We requested one BLAS thread. The environment exposed neither CPU model nor actual BLAS thread count.

## Reproduction

Use the [course repository](https://github.com/deogratiusx/hppl-moe-cpu/tree/91ea241d41d51ff271ab6dd3ee545573378bd16b) with the original paths for B, `checksums.json`, `trace.npz` and `oracle.npz`. Download the weights separately and choose a new directory for each run.

```bash
python -m pip install -r requirements.txt matplotlib
python -m unittest discover -v
python weights.py
python results/B/compare.py --mode gemma --steps 6 --repeat 3 --out runs/b-gemma-new
python report.py runs/b-gemma-new
python results/B/plot_b.py runs/b-gemma-new
python results/B/profile_b.py --mode gemma --repeat 3 > runs/b-gemma-new/profile.csv
python results/B/verify_real.py runs/b-gemma-new > runs/b-gemma-new/audit.json
python results/B/compare.py --mode gemma --steps 6 --repeat 9 --mixed8 --out runs/b-gemma-repeat
python report.py runs/b-gemma-repeat
python results/B/verify_real.py runs/b-gemma-repeat --mixed8 > runs/b-gemma-repeat/audit.json
```

[Algorithm, synthetic checks and MedGemma 2 prediction](../README.md)
