from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Sequence
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer
from tqdm import tqdm

from glam.utils.config import deep_get, load_yaml


def iter_text_files(raw_dir: Path, max_files: int) -> List[Path]:
    files = sorted([p for p in raw_dir.rglob("*") if p.is_file()])
    if max_files and max_files > 0:
        return files[:max_files]
    return files


def train_bpe(
    files: List[Path],
    vocab_size: int,
    min_frequency: int,
    special_tokens: List[str],
    limit_alphabet: int,
) -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.normalizer = Sequence([NFKC()])
    tok.pre_tokenizer = ByteLevel(add_prefix_space=True)

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        limit_alphabet=limit_alphabet,
    )
    tok.train([str(p) for p in files], trainer=trainer)

    tok.post_processor = TemplateProcessing(
        single="<|bos|> $A <|eos|>",
        pair="<|bos|> $A <|eos|> $B:1 <|eos|>:1",
        special_tokens=[
            ("<|bos|>", tok.token_to_id("<|bos|>")),
            ("<|eos|>", tok.token_to_id("<|eos|>")),
        ],
    )
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    raw_dir = Path(deep_get(cfg, "paths.raw_text_dir", "glam/data/raw"))
    out_dir = Path(deep_get(cfg, "paths.tokenizer_dir", "glam/tokenizer/artifacts"))
    out_dir.mkdir(parents=True, exist_ok=True)

    kind = str(deep_get(cfg, "tokenizer.kind", "bpe"))
    vocab_size = int(deep_get(cfg, "tokenizer.vocab_size", 32000))
    min_frequency = int(deep_get(cfg, "tokenizer.min_frequency", 2))
    special_tokens = list(deep_get(cfg, "tokenizer.special_tokens", []))
    limit_alphabet = int(deep_get(cfg, "tokenizer.limit_alphabet", 1000))
    max_files = int(deep_get(cfg, "tokenizer.sample_max_files", 0))

    if kind != "bpe":
        raise ValueError("Only tokenizer.kind=bpe is implemented in this repo right now.")

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"raw_text_dir not found: {raw_dir}. Put text files there (e.g. *.txt)."
        )

    files = iter_text_files(raw_dir, max_files=max_files)
    if not files:
        raise RuntimeError(f"No files found under {raw_dir}.")

    print(f"[tokenizer] training BPE on {len(files)} files, vocab_size={vocab_size}")
    tok = train_bpe(
        files=files,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        limit_alphabet=limit_alphabet,
    )

    tok_json = out_dir / "tokenizer.json"
    tok.save(str(tok_json))
    # Also save vocab/merges for convenience (ByteLevel BPE style).
    vocab, merges = tok.model.get_vocab(), tok.model.get_merges()
    (out_dir / "vocab.json").write_text(
        __import__("json").dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "merges.txt").write_text("\n".join(merges), encoding="utf-8")

    print(f"[tokenizer] saved: {tok_json}")


if __name__ == "__main__":
    main()


