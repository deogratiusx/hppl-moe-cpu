# Working in this repository

Read the [README](README.md), [protocol](docs/PROTOCOL.md) and the brief for your role. The contributor can say “I am working on A” (or B or C). Ask for the role if neither the request nor the branch identifies it. Keep this public course project independent of other projects.

Use [MedGemma 2 26B-A4B-it](docs/MEDGEMMA.md) for the main layer-zero comparison (`--mode medgemma`). For development, use `tiny` or the public Gemma 4 control (`--mode gemma`) and label these runs accordingly. The coordinator runs the integrated MedGemma comparison. Keep credentials private.

| Role | Shared branch | Implementation | Tests | Results |
|---|---|---|---|---|
| [A · Nadezhda](docs/tasks/A.md) | `study/cache` | `a_cache.py` | `tests/test_a.py` | `results/A/` |
| [B · Savva](docs/tasks/B.md) | `study/group` | `b_group.py` | `tests/test_b.py` | `results/B/` |
| [C · Ivan](docs/tasks/C.md) | `study/threads` | `c_parallel.py` | `tests/test_c.py` | `results/C/` |

1. Check the branch against the table and follow the [setup guide](docs/START.md). Run the controls on `tiny` before adding your module and unit tests. Run `python -m unittest tests.test_a` with your role letter. Imports must be free of benchmark side effects.
2. Implement `solve(case, store)` and compare it with the closest control on `dev`. Show how the execution order changes and verify a small example. Profile separately from timing.
3. Edit the files for your role. Use the same data, tolerances, controls and harness across roles. Propose shared fixes separately. Use NumPy and the standard library for the main function. Document any plotting dependencies in your folder.
4. Put a short README, plot script, figure, CSVs and environment details in `results/<role>/`. Git ignores `runs/`. Copy selected outputs under descriptive names. Remove private paths, data and keys. Never commit `cache/`, weights or real records.
5. Document the hypothesis, algorithm, profile, tests, unsuccessful ideas, one prediction before running `test` and human and AI contributions. Review the diff and submit a PR from your branch to `main` with commands and defaults. A fork is optional.
6. The coordinator runs the shared `test` once after integration. Tune on `dev` and retain the original predictions in history regardless of the outcome.

Each contributor should explain their algorithm, bottleneck and independent verification. AI assisted with the four controls and initial harness. Assessment focuses on each contributor’s changes, diagnostics and interpretation.
