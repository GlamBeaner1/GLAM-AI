from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt

from glam.model.rope import RoPECache, apply_rope, build_rope_cache


@dataclass
class GlamGPTConfig:
    n_layers: int
    d_model: int
    n_heads: int
    ffn_size: int
    context_len: int
    vocab_size: int
    dropout: float = 0.1
    rope_theta: float = 10000.0
    gradient_checkpointing: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GlamGPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self._rope_cache: Optional[RoPECache] = None

    def _get_rope(self, t: int, device: torch.device, dtype: torch.dtype) -> RoPECache:
        if (
            self._rope_cache is None
            or self._rope_cache.cos.device != device
            or self._rope_cache.cos.dtype != dtype
            or self._rope_cache.cos.shape[0] < t
        ):
            self._rope_cache = build_rope_cache(
                seq_len=max(t, self.cfg.context_len),
                head_dim=self.head_dim,
                theta=self.cfg.rope_theta,
                device=device,
                dtype=dtype,
            )
        return self._rope_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x)  # [B,T,3C]
        q, k, v = qkv.chunk(3, dim=-1)
        # [B, nh, T, hd]
        q = q.view(b, t, self.cfg.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.cfg.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.cfg.n_heads, self.head_dim).transpose(1, 2)

        rope = self._get_rope(t, device=x.device, dtype=q.dtype)
        q = apply_rope(q, rope)
        k = apply_rope(k, rope)

        # Use PyTorch's optimized attention when available.
        # scaled_dot_product_attention handles causal masking internally.
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.cfg.dropout if self.training else 0.0, is_causal=True
        )  # [B, nh, T, hd]
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        y = self.resid_drop(self.proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, cfg: GlamGPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn_size, bias=False)
        self.fc2 = nn.Linear(cfg.ffn_size, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, cfg: GlamGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GlamGPT(nn.Module):
    def __init__(self, cfg: GlamGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # idx: [B,T]
        b, t = idx.shape
        if t > self.cfg.context_len:
            raise ValueError(f"Sequence length {t} exceeds context_len={self.cfg.context_len}")

        x = self.wte(idx)
        x = self.drop(x)

        for blk in self.blocks:
            if self.cfg.gradient_checkpointing and self.training:
                x = ckpt(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B,T,V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


