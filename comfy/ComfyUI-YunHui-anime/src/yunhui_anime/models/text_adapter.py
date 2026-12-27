"""SparkTextAdapter: projects frozen Spark-X2.6-1.7B hidden states (2048) to
the DiT cross-attention context (context_dim=1536).  Trainable (~87M params).

The Spark backbone itself is NEVER updated.  This adapter is the only text-side
module trained; it is saved separately from the backbone so the official
safetensors/GGUF encode path is untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TextAdapterConfig:
    input_dim: int = 2048
    hidden_dim: int = 2048
    layers: int = 2
    num_heads: int = 8
    mlp_hidden: int = 4096
    out_dim: int = 1536
    norm_eps: float = 1e-6

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TextAdapterConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class AdapterBlock(nn.Module):
    def __init__(self, cfg: TextAdapterConfig):
        super().__init__()
        h = cfg.hidden_dim
        self.h = h
        self.n_heads = cfg.num_heads
        self.head_dim = h // cfg.num_heads
        self.eps = cfg.norm_eps
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.out = nn.Linear(h, h, bias=False)
        self.ff_gate = nn.Linear(h, cfg.mlp_hidden, bias=False)
        self.ff_up = nn.Linear(h, cfg.mlp_hidden, bias=False)
        self.ff_down = nn.Linear(cfg.mlp_hidden, h, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, l, h = x.shape
        n = _rms_norm(x, self.eps)
        qkv = self.qkv(n)
        q, k, v = qkv.split(h, dim=-1)
        q = q.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        # bidirectional self-attention with key-padding mask
        attn_mask = None
        if mask is not None:
            neg = torch.finfo(q.dtype).min
            attn_mask = torch.zeros((b, 1, 1, l), device=q.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~mask.bool()[:, None, None, :], neg)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).reshape(b, l, h)
        x = x + self.out(o)
        n2 = _rms_norm(x, self.eps)
        x = x + self.ff_down(F.silu(self.ff_gate(n2)) * self.ff_up(n2))
        return x


class SparkTextAdapter(nn.Module):
    def __init__(self, config: TextAdapterConfig):
        super().__init__()
        self.config = config
        self.in_norm = nn.LayerNorm(config.input_dim)
        self.in_proj = nn.Linear(config.input_dim, config.hidden_dim, bias=False)
        self.blocks = nn.ModuleList([AdapterBlock(config) for _ in range(config.layers)])
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.out_dim, bias=False)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """hidden: [B,L,input_dim] Spark last hidden state, mask: [B,L] bool (True=valid)."""
        x = self.in_proj(self.in_norm(hidden.to(self.in_norm.weight.dtype)))
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.out_proj(self.final_norm(x))
        if mask is not None:
            x = x * mask.bool()[..., None].to(x.dtype)
        return x


if __name__ == "__main__":
    import torch
    c = TextAdapterConfig()
    m = SparkTextAdapter(c)
    print("adapter params M:", sum(p.numel() for p in m.parameters()) / 1e6)
    h = torch.randn(2, 9, c.input_dim)
    mk = torch.ones(2, 9, dtype=torch.bool); mk[1, 5:] = False
    print(m(h, mk).shape)
