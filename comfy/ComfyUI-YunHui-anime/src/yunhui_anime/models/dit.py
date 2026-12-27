"""YunHui-anime DiT (denoiser) — from-scratch transformer diffusion backbone.

Design (see docs/PLAN.md §4):
  * patchify 16-channel Qwen-Image latent into 2x2 patches -> D=1536 tokens
  * per block: AdaLN-Zero self-attention (2D RoPE) + cross-attention to Spark context
               + SwiGLU MLP
  * flow-matching: predicts velocity v = eps - x0
  * params ~1.5-2B (default 30 layers, d=1536, mlp=6144)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint


@dataclass
class DiTConfig:
    in_channels: int = 16
    patch_size: int = 2
    hidden_size: int = 1536
    depth: int = 30
    num_heads: int = 24
    mlp_hidden: int = 6144
    context_dim: int = 1536
    adaln_hidden: int = 256
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    model_name: str = "YunHui-anime"
    # flags
    gradient_checkpointing: bool = False
    use_qk_norm: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DiTConfig":
        keys = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in keys})


class RMSNorm(nn.Module):
    """RMSNorm with a learnable weight (1D parameter -> optimized by AdamW)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (x * self.weight.float()).to(dtype)


def _rms_norm_nograd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm (for q/k per head)."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_2d(pos_h: torch.Tensor, pos_w: torch.Tensor, head_dim: int,
                  theta: float = 10000.0, device=None):
    """2D RoPE cos/sin of shape [N, head_dim] for a flattened Hp x Wp grid.

    The head_dim is split in two halves: first half rotates by row position (y),
    second half by column position (x). Each half uses standard 1D RoPE frequencies.
    """
    half = head_dim // 2
    assert half % 2 == 0, "head_dim/2 must be even"
    freqs = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32, device=device) / half))
    py = pos_h.float()[:, None] * freqs[None, :]  # [N, half/2]
    px = pos_w.float()[:, None] * freqs[None, :]
    py = torch.cat([py, py], dim=-1)  # [N, half]
    px = torch.cat([px, px], dim=-1)
    cos = torch.cat([py.cos(), px.cos()], dim=-1)  # [N, head_dim]
    sin = torch.cat([py.sin(), px.sin()], dim=-1)
    return cos, sin


def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, N, D]; cos/sin: [N, D]."""
    d = x.shape[-1]
    half = d // 2
    c = cos.to(x.device, dtype=x.dtype)[None, None]
    s = sin.to(x.device, dtype=x.dtype)[None, None]
    x1 = x[..., :half] * c[..., :half] + _rotate_half(x[..., :half]) * s[..., :half]
    x2 = x[..., half:] * c[..., half:] + _rotate_half(x[..., half:]) * s[..., half:]
    return torch.cat([x1, x2], dim=-1)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding + 2-layer MLP (D -> 4D -> D)."""

    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, 4 * hidden_size),
            nn.SiLU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0,1]
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        ang = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class DiTBlock(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        d = cfg.hidden_size
        self.d = d
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.use_qk_norm = cfg.use_qk_norm
        self.norm_eps = cfg.norm_eps

        self.norm1 = RMSNorm(d, cfg.norm_eps)
        self.attn_qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)

        self.norm2 = RMSNorm(d, cfg.norm_eps)
        self.cross_norm = RMSNorm(d, cfg.norm_eps)
        self.cross_q = nn.Linear(d, d, bias=False)
        self.cross_k = nn.Linear(d, d, bias=False)
        self.cross_v = nn.Linear(d, d, bias=False)
        self.cross_out = nn.Linear(d, d, bias=False)

        self.norm3 = RMSNorm(d, cfg.norm_eps)
        self.mlp_gate = nn.Linear(d, cfg.mlp_hidden, bias=False)
        self.mlp_up = nn.Linear(d, cfg.mlp_hidden, bias=False)
        self.mlp_down = nn.Linear(cfg.mlp_hidden, d, bias=False)

        r = cfg.adaln_hidden
        self.adaln_in = nn.Linear(d, r, bias=False)
        self.adaln_out = nn.Linear(r, 6 * d, bias=False)
        nn.init.zeros_(self.adaln_out.weight)  # AdaLN-Zero: start as identity
        self.act = nn.SiLU()
        self._force_flash_sdpa = False

    def _self_attn(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.attn_qkv(x)
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_2d(q, cos, sin)
        k = apply_rope_2d(k, cos, sin)
        if self.use_qk_norm:
            q = _rms_norm_nograd(q, self.norm_eps)
            k = _rms_norm_nograd(k, self.norm_eps)
        if getattr(self, "_force_flash_sdpa", False):
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.attn_out(out)

    def _cross_attn(self, x: torch.Tensor, context: torch.Tensor,
                    context_mask: torch.Tensor | None) -> torch.Tensor:
        b, n, d = x.shape
        l = context.shape[1]
        q = self.cross_q(self.cross_norm(x))
        k = self.cross_k(context)
        v = self.cross_v(context)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = _rms_norm_nograd(q, self.norm_eps)
            k = _rms_norm_nograd(k, self.norm_eps)

        mask = None
        if context_mask is not None:
            # context_mask: [B, L] bool (True=valid).  Empty rows (CFG drop) attend
            # to a zero-context slot at position 0 so the output is exactly 0.
            m = context_mask.bool()
            empty = ~m.any(dim=-1)
            if empty.any():
                m = m.clone()
                m[empty, 0] = True
            # Use an additive float mask instead of bool: ROCm/Flash SDPA backends can
            # produce NaN with boolean masks, while additive finfo.min is backend-stable.
            neg = torch.finfo(q.dtype).min
            mask = torch.zeros((b, 1, 1, l), device=q.device, dtype=q.dtype)
            mask = mask.masked_fill(~m[:, None, None, :], neg)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.cross_out(out)

    def forward(self, x: torch.Tensor, c: torch.Tensor, context: torch.Tensor,
                context_mask: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ad = self.adaln_out(self.act(self.adaln_in(c)))  # [B, 6D]
        sa, ss, sg, ma, ms, mg = ad.chunk(6, dim=-1)

        h = self.norm1(x) * (1 + ss[:, None, :]) + sa[:, None, :]
        x = x + sg[:, None, :] * self._self_attn(h, cos, sin)

        x = x + self._cross_attn(x, context, context_mask)

        h = self.norm3(x) * (1 + ms[:, None, :]) + ma[:, None, :]
        mlp = self.mlp_down(self.act(self.mlp_gate(h)) * self.mlp_up(h))
        x = x + mg[:, None, :] * mlp
        return x


class YunHuiDiT(nn.Module):
    """YunHui-anime denoiser."""

    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        d = config.hidden_size
        ps = config.patch_size
        self.patch_size = ps
        self.in_channels = config.in_channels

        # patchify: Conv2d(16, D, k=2, s=2)
        self.patch_embed = nn.Conv2d(config.in_channels, d, kernel_size=ps, stride=ps)
        self.time_embed = TimestepEmbedder(d)
        self.blocks = nn.ModuleList([DiTBlock(config) for _ in range(config.depth)])
        self.final_norm = RMSNorm(d, config.norm_eps)
        r = config.adaln_hidden
        self.final_adaln_in = nn.Linear(d, r, bias=False)
        self.final_adaln_out = nn.Linear(r, 2 * d, bias=False)
        nn.init.zeros_(self.final_adaln_out.weight)
        self.act = nn.SiLU()
        self.head = nn.Linear(d, ps * ps * config.in_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.gradient_checkpointing = config.gradient_checkpointing

    # ---- helpers ---------------------------------------------------------
    def _rope(self, hp: int, wp: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ys = torch.arange(hp, device=device)
        xs = torch.arange(wp, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pos_h = grid_y.reshape(-1)
        pos_w = grid_x.reshape(-1)
        cos, sin = build_rope_2d(pos_h, pos_w, self.config.head_dim,
                                 self.config.rope_theta, device=device)
        return cos.to(dtype), sin.to(dtype)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor,
                context_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B,16,H,W] normalized latents; t: [B] in [0,1]; context: [B,L,context_dim]."""
        b, c, h, w = x.shape
        ps = self.patch_size
        if h % ps or w % ps:
            raise ValueError(f"H,W must be divisible by patch_size={ps}, got {h}x{w}")
        tokens = self.patch_embed(x)               # [B,D,Hp,Wp]
        hp, wp = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2)  # [B,N,D]

        c_emb = self.time_embed(t)                 # [B,D]
        cos, sin = self._rope(hp, wp, x.device, tokens.dtype)

        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = grad_checkpoint(blk, tokens, c_emb, context, context_mask, cos, sin,
                                         use_reentrant=False)
            else:
                tokens = blk(tokens, c_emb, context, context_mask, cos, sin)

        shift, scale = self.final_adaln_out(self.act(self.final_adaln_in(c_emb))).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1 + scale[:, None, :]) + shift[:, None, :]
        out = self.head(tokens)                    # [B,N,ps*ps*C]
        out = out.reshape(b, hp, wp, ps, ps, c).permute(0, 5, 1, 3, 2, 4)  # [B,C,Hp,ps,Wp,ps]
        out = out.reshape(b, c, hp * ps, wp * ps)
        return out


def count_parameters(module: nn.Module, trainable_only: bool = True) -> dict:
    total = sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))
    return {"total": total, "total_b": total / 1e9}


if __name__ == "__main__":  # quick self-check
    cfg = DiTConfig()
    with torch.device("meta"):
        m = YunHuiDiT(cfg)
    print(cfg.model_name, count_parameters(m))
