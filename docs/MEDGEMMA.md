# MedGemma 2 26B-A4B-it on CPU

**Which implementation computes the routed branch fastest under a fixed memory budget?** All three use [the 26B-A4B-it model](https://huggingface.co/google/medgemma-2-26B-A4B-it). The [4B variant](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) has a different architecture.

Use `--mode medgemma` for the main comparison. The coordinator can benchmark all three implementations together. Contributors can develop `solve(case, store)` using `tiny` and public Gemma 4 data. See the [MedGemma 2 pilot](../results/pilot/medgemma/summary.csv).

## Initial routing check

Both models produced identical token IDs at all 192 positions across 16 synthetic texts and the first 12 tokens after BOS. Comparing unordered sets of eight experts, 145 positions matched and 47 differed by one expert. In total 1,489 of 1,536 assignments matched (96.94%). Preparation reports the overlap even on a cache hit.

For `mixed`, B=8 and six steps, both models yielded 133 groups. Expert identity can change while `group` performs the same number of expansions. Check timing and reuse across steps separately. This small layer-zero `dev` sample includes a common prefix.

## Access

1. Sign in to Hugging Face and review the [HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms). Request access on the [model page](https://huggingface.co/google/medgemma-2-26B-A4B-it) if you agree to share your primary email and username with Google.
2. Use the same account for Python. Create a token with read access scoped to the model in [Hugging Face settings](https://huggingface.co/settings/tokens). Keep it out of notebooks, command arguments, Git, messages and result archives. See the [gated model guide](https://huggingface.co/docs/hub/models-gated).
3. Only the coordinator needs access for the shared run. Each person running the model independently needs their own authorization.

### Google Colab

In the [notebook](https://colab.research.google.com/github/deogratiusx/hppl-moe-cpu/blob/main/colab.ipynb), select CPU, review the branch and keep `MODEL = "medgemma"`. Add `HF_TOKEN` to Secrets and grant notebook access. Use `FINAL = False` for the pilot and `True` after integration. Section 2 prepares the selected model. Choose `MODEL = "gemma"` for the public control. The archive contains only `runs/`.

### Local setup

Install the dependencies in the active environment. On Linux you can install CPU PyTorch first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. Use the regular torch package on Mac. All calculations run on CPU.

```bash
python -m pip install -r requirements-medgemma.txt
hf auth login --no-add-to-git-credential
python prepare_medgemma.py --check
python prepare_medgemma.py
python bench.py --mode medgemma --split dev --steps 6 --repeat 3 --batch 1 8 --out runs/medical-dev
python report.py runs/medical-dev
python plot.py runs/medical-dev
```

Skip login if already authenticated. `--check` verifies access, configuration and headers before loading matrices. Preparation downloads selected safetensors ranges, about 1.7 GB plus Python packages. Allow 3 GiB of disk space in addition to dependencies. Rerun after interruption to reuse completed expert files.

## What the loader verifies

The [loader](../prepare_medgemma.py) reads the tensor index at a [pinned revision](https://huggingface.co/google/medgemma-2-26B-A4B-it/tree/7b3cfd24a9016d61812993108993b225c840f38e). It checks BF16 dtype, dimensions, K=8 and HTTP response ranges, then reads selected embeddings, attention, normalization, router and layer-zero expert matrices. It recomputes routes, coefficients and an independent Transformers reference on CPU. Access failures stop the run.

Files stay in `cache/medgemma/<revision>/`, including `trace.npz`, `oracle.npz` and SHA-256 hashes. Checksums detect subsequent changes. Keep weights and derived arrays local. Once prepared, benchmarks run offline. `python prepare_medgemma.py --public-check` separately downloads public Gemma data and verifies published hashes of weights, routes and reference outputs.

## Held-out layer-zero comparison

The [layer-zero protocol](PROTOCOL.md) uses two round-robin workers. Leave `MOE_SCHEDULE` unset for this run. For an additional control on the same CPU, run `python weights.py` and repeat with `--mode gemma` and a fresh output directory such as `runs/final-gemma`.

```bash
python bench.py --workers 2 --mode medgemma --split test --steps 12 --repeat 7 --batch 1 4 8 --slots 8 --methods serial lru group combined a_cache b_group c_parallel --out runs/final-medgemma
python report.py runs/final-medgemma
python plot.py runs/final-medgemma
```

Compare matched batches and positions within each model. Preparation reports the fraction of matching token IDs on dev. When tokenization matches, compare the expert sets by the number shared out of eight. Matching expert IDs do not guarantee identical weights. If tokenization differs, compare within-batch reuse statistics. Report expansions and time together. This experiment measures one layer and leaves clinical quality and end-to-end effects open.
