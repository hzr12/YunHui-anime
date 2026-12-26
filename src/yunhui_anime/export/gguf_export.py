"""Export a trained YunHui-anime checkpoint to a ComfyUI-GGUF compatible .gguf file.

Layout: GGUF v3, one tensor per model weight (standard names `dit.*`/`adapter.*`),
config as GGUF metadata KV pairs.  Read back by
`yunhui_anime.export.gguf_reader.read_gguf` (also used by the ComfyUI node pack).

Quantization: f32/f16 exact; Q8_0 is the quality-gated quantized target
(docs/PLAN.md §6: Q8 vs BF16 rel-err < 1e-2 on test tensors).  bf16 is stored as
f32 because GGUF has no native bf16 type.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import torch

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12


def _q8_0_quantize(w: torch.Tensor) -> bytes:
    assert w.numel() % 32 == 0, "Q8_0 requires numel % 32 == 0"
    wf = w.float().view(-1, 32)
    amax = wf.abs().amax(dim=1)
    scale = (amax / 127.0).clamp_min(1e-30)
    q = (wf / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    scale_bytes = scale.half().view(torch.uint8).numpy().tobytes()
    out = bytearray()
    for i in range(q.shape[0]):
        out += scale_bytes[i * 2 : (i + 1) * 2]
        out += q[i].numpy().tobytes()
    return bytes(out)


def _tensor_bytes(t: torch.Tensor, qtype: int) -> bytes:
    if qtype == GGML_F32:
        return t.float().numpy().tobytes()
    if qtype == GGML_F16:
        return t.half().numpy().tobytes()
    if qtype == GGML_Q8_0:
        return _q8_0_quantize(t)
    if qtype == GGML_Q4_K:
        from .q4k_quant import quantize_q4_k
        return quantize_q4_k(t.float().numpy())
    raise ValueError(f"quant type {qtype} not supported")


def _gguf_string(s: str) -> bytes:
    # GGUF v3 string = uint64 length + bytes
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_value(v, vtype: int) -> bytes:
    if vtype == 4:
        return struct.pack("<I", v)
    if vtype == 5:
        return struct.pack("<i", v)
    if vtype == 8:
        return _gguf_string(v)
    if vtype == 10:
        out = struct.pack("<I", 8) + struct.pack("<Q", len(v))
        for s in v:
            out += _gguf_string(s)
        return out
    raise ValueError(vtype)


def _write_gguf(path: Path, tensors: dict, meta: dict) -> int:
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, (vtype, value) in meta.items():
        buf += _gguf_string(k) + struct.pack("<I", vtype) + _gguf_value(value, vtype)
    infos = bytearray()
    data = bytearray()
    for name, (qtype, shape, raw) in tensors.items():
        pad = (-len(data)) % 32
        data += b"\0" * pad
        infos += _gguf_string(name) + struct.pack("<I", len(shape))
        infos += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        infos += struct.pack("<I", qtype)
        infos += struct.pack("<Q", len(data))  # offset after this tensor's 32B alignment pad
        data += raw
    buf += infos
    pad = (-len(buf)) % 32
    buf += b"\0" * pad
    buf += data
    path.write_bytes(bytes(buf))
    return len(buf)


def quantize_choice(s: str) -> int:
    return {"f32": GGML_F32, "f16": GGML_F16, "q8_0": GGML_Q8_0,
            "q4_k_m": GGML_Q4_K}[s.lower()]


def export_checkpoint(ckpt: Path, out: Path, quant: str = "q8_0") -> int:
    from safetensors.torch import load_file
    sd = load_file(str(Path(ckpt) / "model.safetensors"))
    cfg = {}
    mp = Path(ckpt) / "meta.json"
    if mp.exists():
        meta_all = json.loads(mp.read_text(encoding="utf-8"))
        cfg = meta_all.get("extra", meta_all)

    qtype = quantize_choice(quant)
    tensors = {}
    for name, t in sorted(sd.items()):
        if t.ndim not in (1, 2, 4):
            continue
        if t.ndim == 4:
            # conv weights (patch_embed): export as F16 with full 4D shape
            raw = _tensor_bytes(t, GGML_F16)
            tensors[name] = (GGML_F16, list(t.shape), raw)
            continue
        # GGUF q8_0 blocks run along the last (fastest) gguf dim, which is torch shape[0].
        # gguf-py also validates that the *byte* row length is a multiple of the block size,
        # so both torch dims must be multiples of 32 for a clean q8 export.
        if qtype == GGML_Q4_K:
            qt = qtype if (t.ndim == 2 and t.shape[0] % 256 == 0 and t.shape[1] % 256 == 0) else GGML_Q8_0
        else:
            qt = qtype if (t.ndim == 2 and t.shape[0] % 32 == 0 and t.shape[1] % 32 == 0) else GGML_F16
        raw = _tensor_bytes(t, qt)
        tensors[name] = (qt, list(t.shape), raw)

    meta = {
        "general.architecture": (8, "yunhui-anime"),
        "general.name": (8, "YunHui-anime"),
        "yunhui.quant": (8, quant),
        "yunhui.dit.depth": (4, int(cfg.get("dit", {}).get("depth", 30))),
        "yunhui.dit.hidden_size": (4, int(cfg.get("dit", {}).get("hidden_size", 1536))),
        "yunhui.dit.num_heads": (4, int(cfg.get("dit", {}).get("num_heads", 24))),
        "yunhui.dit.mlp_hidden": (4, int(cfg.get("dit", {}).get("mlp_hidden", 6144))),
        "yunhui.dit.context_dim": (4, int(cfg.get("dit", {}).get("context_dim", 1536))),
        "yunhui.dit.adaln_hidden": (4, int(cfg.get("dit", {}).get("adaln_hidden", 256))),
        "yunhui.dit.patch_size": (4, int(cfg.get("dit", {}).get("patch_size", 2))),
        "yunhui.dit.in_channels": (4, int(cfg.get("dit", {}).get("in_channels", 16))),
        "yunhui.adapter.input_dim": (4, int(cfg.get("adapter", {}).get("input_dim", 2048))),
        "yunhui.adapter.hidden_dim": (4, int(cfg.get("adapter", {}).get("hidden_dim", 2048))),
        "yunhui.adapter.layers": (4, int(cfg.get("adapter", {}).get("layers", 2))),
        "yunhui.adapter.num_heads": (4, int(cfg.get("adapter", {}).get("num_heads", 8))),
        "yunhui.adapter.mlp_hidden": (4, int(cfg.get("adapter", {}).get("mlp_hidden", 4096))),
        "yunhui.adapter.out_dim": (4, int(cfg.get("adapter", {}).get("out_dim", 1536))),
        "yunhui.source_step": (4, int(cfg.get("step", 0))),
    }
    n = _write_gguf(Path(out), tensors, meta)
    print(f"wrote {out} ({n/1e6:.1f} MB, {len(tensors)} tensors, quant={quant})")
    return n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q8_0", choices=["f32", "f16", "q8_0"])
    a = ap.parse_args()
    export_checkpoint(Path(a.ckpt), Path(a.out), a.quant)
