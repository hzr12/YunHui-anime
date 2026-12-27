"""Spark-X2.6-1.7B GGUF backend (official XHToken/Spark-X2.6-1.7B-GGUF).

Loads the official GGUF quantization (Q4_K_M / Q8_0 / F16) via gguf-py
dequantization, maps `blk.*`/`token_embd`/`output_norm` tensors onto the
`Spark2_5Model` architecture from modeling_spark.py, and returns last hidden
states [B,L,2048] for SparkTextAdapter.  No llama.cpp binary or ComfyUI-GGUF
CLIP loader is needed.

GGUF qtypes observed in XHToken/Spark-X2.6-1.7B-GGUF:
  F32=0, Q8_0=8, Q4_K=12, Q6_K=14, BF16=30
gguf-py dequantizes all of these to fp32 numpy arrays.

Known limitation: RoPE for Spark2_5 has two domains (sliding full with partial
rotary factor 1.0/0.25 and different rope_theta).  This backend uses the
full-attention RoPE (theta=5e6) for all layers; a future refinement can match
per-layer sliding/full RoPE from config.layer_types.  Headwise sigmoid attention
gate, GQA (8/2 heads), and GELU MLP match modeling_spark.py exactly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


LAYER_TYPES = (["sliding_attention"] * 3 + ["full_attention"]) * 7  # 28 layers


def dequant_gguf(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    import gguf
    r = gguf.GGUFReader(str(path))
    meta = {}
    for f in r.fields:
        try:
            v = f.parts[-1]
            if hasattr(v, "tobytes"):
                meta[f.name] = v.tobytes().decode("utf-8", "ignore")
            elif hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
                meta[f.name] = [x.tobytes().decode("utf-8", "ignore") if hasattr(x, "tobytes") else x
                                for x in v[:8]]
            else:
                meta[f.name] = v
        except Exception:
            pass
    sd = {}
    for t in r.tensors:
        arr = np.asarray(t.data)
        qt = t.tensor_type
        if qt not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16,
                      gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_K,
                      gguf.GGMLQuantizationType.Q6_K):
            arr = gguf.quants.dequantize(np.asarray(t.data, dtype=np.uint8), qt)
        elif qt == gguf.GGMLQuantizationType.BF16:
            arr = arr.astype(np.float32)  # bf16 bits reinterpreted by gguf-py
        dims = tuple(reversed(t.shape))  # GGUF dims are reversed
        if arr.size != int(np.prod(dims)):
            arr = gguf.quants.dequantize(np.asarray(t.data, dtype=np.uint8), qt)
        sd[t.name] = arr.reshape(dims).astype(np.float32)
    return meta, sd


class _RMSNorm(nn.Module):
    def __init__(self, h: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(h))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        return (self.weight.float() * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(dt)


class _SparkLayer(nn.Module):
    def __init__(self, cfg: dict, idx: int):
        super().__init__()
        h, nh, nkv, hd, inter = (int(cfg[k]) for k in
            ("hidden_size", "num_heads", "num_kv_heads", "head_dim", "ffn_dim"))
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.input_norm = _RMSNorm(h, float(cfg.get("rms_eps", 1e-6)))
        self.post_norm = _RMSNorm(h, float(cfg.get("rms_eps", 1e-6)))
        self.qkv = nn.Linear(h, nh * hd + 2 * nkv * hd, bias=False)
        self.g = nn.Linear(h, nh, bias=False)
        self.out = nn.Linear(nh * hd, h, bias=False)
        self.gate = nn.Linear(h, inter, bias=False)
        self.up = nn.Linear(h, inter, bias=False)
        self.down = nn.Linear(inter, h, bias=False)

    def forward(self, x, cos, sin, mask):
        b, l, _ = x.shape
        h = self.input_norm(x)
        qkv = self.qkv(h)
        qd, kvd = self.nh * self.hd, self.nkv * self.hd
        q, k, v = qkv[..., :qd], qkv[..., qd:qd+kvd], qkv[..., qd+kvd:]
        q = q.view(b, l, self.nh, self.hd).transpose(1, 2)
        k = k.view(b, l, self.nkv, self.hd).transpose(1, 2)
        v = v.view(b, l, self.nkv, self.hd).transpose(1, 2)
        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin
        k = k.repeat_interleave(self.nh // self.nkv, dim=1)
        v = v.repeat_interleave(self.nh // self.nkv, dim=1)
        scale = 1.0 / math.sqrt(self.hd)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale
        att = att + mask
        att = F.softmax(att, dim=-1)
        o = torch.matmul(att, v)
        gate = torch.sigmoid(self.g(h).float()).to(o.dtype)
        o = o * gate.transpose(1, 2).unsqueeze(-1)
        o = self.out(o.transpose(1, 2).reshape(b, l, -1))
        x = x + o
        h2 = self.post_norm(x)
        x = x + self.down(F.gelu(self.gate(h2)) * self.up(h2))
        return x


def _rot(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class SparkGGUFBackend:
    """Interface-compatible with SparkHFBackend: encode_ids / encode_texts."""
    def __init__(self, path: str | Path, device=None, dtype=torch.bfloat16, max_length: int = 64,
                 tokenizer_dir: str | Path | None = None):
        from transformers import AutoTokenizer
        self.path = Path(path)
        meta, sd = dequant_gguf(self.path)
        cfg = {
            "hidden_size": int(meta.get("spark2_5.embedding_length", 2048)),
            "num_heads": int(meta.get("spark2_5.attention.head_count", 8)),
            "num_kv_heads": int(meta.get("spark2_5.attention.head_count_kv", 2)),
            "head_dim": int(meta.get("spark2_5.attention.key_length", 256)),
            "ffn_dim": int(meta.get("spark2_5.feed_forward_length", 6656)),
            "rms_eps": float(meta.get("spark2_5.attention.layer_norm_rms_epsilon", 1e-6)) or 1e-6,
            "block_count": int(meta.get("spark2_5.block_count", 28)),
        }
        self.hidden_size = cfg["hidden_size"]
        self.max_length = max_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        self.model = nn.ModuleList([_SparkLayer(cfg, i) for i in range(cfg["block_count"])]).to(self.device, dtype)
        self.embedding = nn.Embedding(int(meta.get("spark2_5.vocab_size", 131072)), cfg["hidden_size"]).to(self.device, dtype)
        self.norm = _RMSNorm(cfg["hidden_size"], cfg["rms_eps"]).to(self.device, dtype)
        # map GGUF keys -> module tensors
        with torch.no_grad():
            self.embedding.weight.copy_(torch.from_numpy(sd["token_embd.weight"]).to(self.device, dtype))
            self.norm.weight.copy_(torch.from_numpy(sd["output_norm.weight"]).to(self.device, dtype))
            for i, layer in enumerate(self.model):
                p = f"blk.{i}."
                layer.input_norm.weight.copy_(torch.from_numpy(sd[p + "attn_norm.weight"]).to(self.device, dtype))
                layer.post_norm.weight.copy_(torch.from_numpy(sd[p + "ffn_norm.weight"]).to(self.device, dtype))
                layer.qkv.weight.copy_(torch.from_numpy(sd[p + "attn_qkv.weight"]).to(self.device, dtype))
                layer.g.weight.copy_(torch.from_numpy(sd[p + "attn_gate.weight"]).to(self.device, dtype))
                layer.out.weight.copy_(torch.from_numpy(sd[p + "attn_output.weight"]).to(self.device, dtype))
                layer.gate.weight.copy_(torch.from_numpy(sd[p + "ffn_gate.weight"]).to(self.device, dtype))
                layer.up.weight.copy_(torch.from_numpy(sd[p + "ffn_up.weight"]).to(self.device, dtype))
                layer.down.weight.copy_(torch.from_numpy(sd[p + "ffn_down.weight"]).to(self.device, dtype))
        self.model.eval()
        # tokenizer: prefer HF snapshot dir from Spark-X2.6-1.7B repo if present
        tok_dir = Path(tokenizer_dir) if tokenizer_dir else self.path.parent
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True, use_fast=True)
        except Exception:
            self.tokenizer = None
        self._cos, self._sin = None, None

    def _rope(self, seq_len: int):
        if self._cos is not None and self._cos.shape[1] >= seq_len:
            return self._cos[:, :seq_len], self._sin[:, :seq_len]
        hd = 256
        inv = 1.0 / (5000000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(seq_len, dtype=torch.float32)
        ang = torch.outer(pos, inv)
        self._cos = torch.cos(ang)[None, :, None, :].to(self.device, self.dtype)
        self._sin = torch.sin(ang)[None, :, None, :].to(self.device, self.dtype)
        return self._cos, self._sin

    @torch.no_grad()
    def encode_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        b, l = input_ids.shape
        x = self.embedding(input_ids)
        cos, sin = self._rope(l)
        mask = torch.full((b, 1, 1, l), float("-inf"), device=self.device, dtype=x.dtype)
        if attention_mask is not None:
            mask = mask.masked_fill(attention_mask.bool()[:, None, None, :], 0.0)
        else:
            mask = torch.zeros((b, 1, 1, l), device=self.device, dtype=x.dtype)
        for layer in self.model:
            x = layer(x, cos, sin, mask)
        return self.norm(x)

    @torch.no_grad()
    def encode_texts(self, texts, max_length=None, device=None):
        ml = max_length or self.max_length
        tok = self.tokenizer(texts, padding=True, truncation=True, max_length=ml, return_tensors="pt")
        ids = tok["input_ids"].to(self.device)
        m = tok["attention_mask"].to(self.device)
        return self.encode_ids(ids, m), m.bool()
