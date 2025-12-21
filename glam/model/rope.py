from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RoPECache:
    cos: torch.Tensor  # [T, head_dim/2]
    sin: torch.Tensor  # [T, head_dim/2]


def build_rope_cache(
    *,
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> RoPECache:
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    half = head_dim // 2
    # inv_freq: [half]
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    # positions: [T]
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, half]
    cos = freqs.cos().to(dtype=dtype)
    sin = freqs.sin().to(dtype=dtype)
    return RoPECache(cos=cos, sin=sin)


def apply_rope(x: torch.Tensor, cache: RoPECache) -> torch.Tensor:
    """
    x: [B, nh, T, hd]
    RoPE applied to last dimension (hd), using cache for T.
    """
    b, nh, t, hd = x.shape
    half = hd // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    cos = cache.cos[:t].unsqueeze(0).unsqueeze(0)  # [1,1,T,half]
    sin = cache.sin[:t].unsqueeze(0).unsqueeze(0)  # [1,1,T,half]
    # rotate: (x1, x2) -> (x1*cos - x2*sin, x1*sin + x2*cos)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


