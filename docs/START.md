# Original team workflow

This guide records how the contributors worked on separate branches. For the integrated submission, stay on `main` and follow the [review instructions](../README.md). Paths below follow the integrated layout.

We share [one repository](https://github.com/deogratiusx/hppl-moe-cpu) with one branch per contributor. Send Ivan your GitHub username or profile link in the team chat and accept the invitation for push access. Anyone can clone the project.

| Contributor | Branch | Task | Files to commit |
|---|---|---|---|
| Nadezhda · A | [`study/cache`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/cache) | [Caching](tasks/A.md) | `a_cache.py`, `tests/test_a.py`, `results/A/` |
| Savva · B | [`study/group`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/group) | [Grouping](tasks/B.md) | `b_group.py`, `tests/test_b.py`, `results/B/` |
| Ivan · C | [`study/threads`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/threads) | [CPU threads](tasks/C.md) | `c_parallel.py`, `tests/test_c.py`, `results/C/` |

## 1. Clone the project and switch branches

Open a terminal in your projects directory. For an existing clone, run `git fetch origin` from the project root and skip the clone step.

```bash
git clone https://github.com/deogratiusx/hppl-moe-cpu.git
cd hppl-moe-cpu
```

Run only the command for your role. All three branches already exist.

| Nadezhda | Savva | Ivan |
|---|---|---|
| `git switch study/cache` | `git switch study/group` | `git switch study/threads` |

```bash
git branch --show-current
git pull --ff-only
```

The first command shows your branch. The second downloads the latest changes. Before the next session, commit your work, check the branch and run `git pull --ff-only`.

## 2. Run a smoke test with synthetic weights

On macOS or Linux with Python 3.11–3.13, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python bench.py --mode tiny --repeat 2 --out runs/smoke
```

In Windows PowerShell, run `py -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe bench.py --mode tiny --repeat 2 --out runs/smoke`.

A successful test creates `runs/smoke/DONE`. Choose a new directory for the next run, such as `runs/smoke2`. The test works on a CPU without a model download or Hugging Face account.

Open your assignment from the table. If you use an agent, open the repository folder and give it this prompt.

> Read AGENTS.md and docs/PROTOCOL.md. Identify my role from the branch and open the task. Help me work through it starting with the tiny test. Explain the algorithm, tests and measurements so I can defend the work myself. Work only on my branch.

## 3. Commit and push to GitHub

Use `git status` to inspect changes. Stage only completed files for your role with `git add`. For the first implementation commit, choose the command in your column.

| Nadezhda | Savva | Ivan |
|---|---|---|
| `git add a_cache.py` | `git add b_group.py` | `git add c_parallel.py` |

```bash
git status
git diff --cached
git commit -m "Add first implementation"
git push -u origin HEAD
```

`git commit` records staged changes locally and `git push` publishes them on your current branch. Verify the branch first. Press `q` to close a long diff. Keep tokens, model weights, `.venv/` and `cache/` private.

For further changes, stage the relevant files, run `git commit -m "Describe the changes"` and push. For example, Nadezhda can stage tests and results with `git add tests/test_a.py results/A/`.

## 4. Submit for review

On GitHub, open [Pull requests](https://github.com/deogratiusx/hppl-moe-cpu/pulls) and select **New pull request**. Choose `main` as the base and your branch for comparison. Select **Create pull request**, add commands, findings and your MedGemma 2 prediction, then share the link with the team. Further pushes update the same PR.

Ivan integrates the three branches and runs the [final experiment](PROTOCOL.md) on one CPU. Use a PR for changes to `main`. For a 403 error, confirm that Git uses the account that accepted the invitation. For a non-fast-forward error, share the error with the team and avoid force-pushing.
