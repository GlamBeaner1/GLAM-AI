from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Iterator, Set


_WS_RE = re.compile(r"\s+")


def normalize_utf8(s: str) -> str:
    # NFKC reduces "look-alike" forms; keep it simple + deterministic.
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00a0", " ")  # NBSP
    return s


def clean_lines(
    lines: Iterable[str],
    *,
    min_line_chars: int,
    dedupe: bool,
    normalize: bool,
) -> Iterator[str]:
    seen: Set[str] = set()
    for line in lines:
        line = line.strip("\r\n")
        if normalize:
            line = normalize_utf8(line)
        line = _WS_RE.sub(" ", line).strip()
        if len(line) < min_line_chars:
            continue
        if dedupe:
            if line in seen:
                continue
            seen.add(line)
        yield line


