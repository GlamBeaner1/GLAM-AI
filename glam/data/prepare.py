from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

from glam.data.text_clean import clean_lines
from glam.tokenizer.io import load_tokenizer
from glam.utils.config import deep_get, load_yaml


def iter_text_files(raw_dir: Path) -> List[Path]:
    return sorted([p for p in raw_dir.rglob("*") if p.is_file()])


def read_all_lines(files: List[Path]) -> List[str]:
    lines: List[str] = []
    for p in files:
        try:
            lines.extend(p.read_text(encoding="utf-8", errors="ignore").splitlines())
        except Exception:
            # Best-effort; skip unreadable files.
            continue
    return lines


def split_train_valid(lines: List[str], valid_ratio: float) -> Tuple[List[str], List[str]]:
    if not (0.0 < valid_ratio < 1.0):
        return lines, []
    n = len(lines)
    n_valid = max(1, int(math.floor(n * valid_ratio)))
    # Deterministic split: last chunk for valid.
    return lines[:-n_valid], lines[-n_valid:]


def encode_to_uint16(tok: Tokenizer, lines: List[str]) -> np.ndarray:
    # We store a flat stream of token ids. Tokenizer adds BOS/EOS via post-processor.
    ids: List[int] = []
    for s in tqdm(lines, desc="tokenizing", dynamic_ncols=True):
        enc = tok.encode(s)
        ids.extend(enc.ids)
    arr = np.asarray(ids, dtype=np.uint32)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.uint16)
    if arr.max() >= 65536:
        raise ValueError(
            f"Token id overflow for uint16: max_id={int(arr.max())}. "
            "Use vocab_size <= 65535."
        )
    return arr.astype(np.uint16, copy=False)


def write_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(str(path))


def write_meta(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    raw_dir = Path(deep_get(cfg, "paths.raw_text_dir", "glam/data/raw"))
    tok_dir = Path(deep_get(cfg, "paths.tokenizer_dir", "glam/tokenizer/artifacts"))
    train_bin = Path(deep_get(cfg, "paths.train_bin", "glam/data/train.bin"))
    valid_bin = Path(deep_get(cfg, "paths.valid_bin", "glam/data/valid.bin"))

    valid_ratio = float(deep_get(cfg, "data.valid_ratio", 0.01))
    min_line_chars = int(deep_get(cfg, "data.min_line_chars", 32))
    dedupe = bool(deep_get(cfg, "data.dedupe", True))
    normalize = bool(deep_get(cfg, "data.normalize_utf8", True))

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_text_dir not found: {raw_dir}")

    tok = load_tokenizer(tok_dir)

    files = iter_text_files(raw_dir)
    if not files:
        raise RuntimeError(f"No raw files found in {raw_dir}")

    raw_lines = read_all_lines(files)
    cleaned = list(
        clean_lines(raw_lines, min_line_chars=min_line_chars, dedupe=dedupe, normalize=normalize)
    )
    if not cleaned:
        raise RuntimeError("No usable lines after cleaning. Adjust filters or add more data.")

    train_lines, valid_lines = split_train_valid(cleaned, valid_ratio=valid_ratio)
    print(f"[data] lines: total={len(cleaned)} train={len(train_lines)} valid={len(valid_lines)}")

    train_ids = encode_to_uint16(tok, train_lines)
    write_bin(train_bin, train_ids)
    write_meta(
        train_bin.with_suffix(".meta.json"),
        {"dtype": "uint16", "num_tokens": int(train_ids.size)},
    )

    if valid_lines:
        valid_ids = encode_to_uint16(tok, valid_lines)
        write_bin(valid_bin, valid_ids)
        write_meta(
            valid_bin.with_suffix(".meta.json"),
            {"dtype": "uint16", "num_tokens": int(valid_ids.size)},
        )
    else:
        print("[data] valid split disabled or empty; skipping valid.bin")

    print(f"[data] wrote: {train_bin} (+ meta), {valid_bin} (+ meta if present)")


if __name__ == "__main__":
    main()


