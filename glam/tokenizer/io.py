from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


def load_tokenizer(tokenizer_dir: str | Path) -> Tokenizer:
    tdir = Path(tokenizer_dir)
    path = tdir / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {path}. Train it with: "
            f"python -m glam.tokenizer.train_tokenizer --config glam/config.yaml"
        )
    return Tokenizer.from_file(str(path))


