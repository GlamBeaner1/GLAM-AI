# GLAM-100M (from scratch)

Train a ~100M parameter **decoder-only Transformer** from **random initialization** (no pretrained weights), end-to-end: **tokenizer → dataset → training → eval → inference**, designed to be **Colab-safe** (checkpoint + resume) and supported by **GitHub Actions** (CI + smoke training + deployable inference artifacts).

## Quickstart (local or Colab)

### 1) Install

```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 2) Prepare data (text → tokenizer → tokenized .bin)

Put raw text files under `glam/data/raw/` (e.g. `*.txt`). Then:

```bash
python -m glam.tokenizer.train_tokenizer --config glam/config.yaml
python -m glam.data.prepare --config glam/config.yaml
```

This creates:
- `glam/tokenizer/artifacts/tokenizer.json` (+ vocab/merges)
- `glam/data/train.bin`, `glam/data/valid.bin`

### 3) Train (checkpointing + auto-resume)

```bash
python -m glam.train --config glam/config.yaml
```

Checkpoints land in `glam/checkpoints/`. Training auto-resumes from `glam/checkpoints/latest.pt` if present.

### 4) Evaluate perplexity

```bash
python -m glam.eval --config glam/config.yaml --checkpoint glam/checkpoints/latest.pt
```

### 5) Inference

```bash
python -m glam.infer --config glam/config.yaml --checkpoint glam/checkpoints/latest.pt --prompt "Once upon a time" --max_new_tokens 128 --temperature 0.8 --top_k 50
```

## GitHub Actions

- `ci.yml`: unit tests + import checks
- `train.yml`: CPU **smoke training** (tiny config, few steps) + eval + artifacts
- `deploy.yml`: packages inference scripts as an artifact on pushes to `main`

## Notes

- Default `glam/config.yaml` matches the target architecture (~100M). For CI/smoke runs use `glam/config_smoke.yaml`.
- Data sources (Wikipedia / public domain books / small code) are intentionally user-provided. This repo includes cleaning + packing utilities but does not vendor large datasets.


