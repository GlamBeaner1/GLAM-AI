from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PackedBinInfo:
    path: Path
    num_tokens: int
    dtype: str


class PackedBinaryDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Loads a flat token stream from a .bin file (uint16) and returns (x, y) blocks:
      x: [T] tokens
      y: [T] next-token targets
    where T = context_len.
    """

    def __init__(self, bin_path: str | Path, context_len: int):
        self.bin_path = Path(bin_path)
        self.context_len = int(context_len)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Token bin not found: {self.bin_path}")

        # Memory-map for large datasets.
        self._mmap = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(self._mmap.shape[0])

        # We need context_len+1 tokens to form one training example.
        self._n = max(0, self.num_tokens - (self.context_len + 1))

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(idx)
        if i < 0 or i >= self._n:
            raise IndexError(i)
        # Slice is view on memmap -> convert to torch on demand.
        chunk = np.asarray(self._mmap[i : i + self.context_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


