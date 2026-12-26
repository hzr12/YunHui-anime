"""Minimal GGUF reader + Q8_0 dequantizer for YunHui-anime (ComfyUI node pack).

Only supports what our exporter writes: GGUF v3, u32/i32/string/array-of-string KV
metadata, tensors of type F32 / F16 / Q8_0.  Mirrors gguf-py's binary layout so the
files are also readable by llama.cpp-style tools.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12


def _read_str(b: memoryview, off: int):
    (n,) = struct.unpack_from("<Q", b, off)  # GGUF v3 string = uint64 len + bytes
    off += 8
    s = bytes(b[off : off + n]).decode("utf-8")
    return s, off + n


def _read_value(b: memoryview, off: int, vtype: int):
    if vtype == 4:
        (v,) = struct.unpack_from("<I", b, off)
        return v, off + 4
    if vtype == 5:
        (v,) = struct.unpack_from("<i", b, off)
        return v, off + 4
    if vtype == 8:
        return _read_str(b, off)
    if vtype == 10:  # array of strings
        (elem_type, count) = struct.unpack_from("<IQ", b, off)
        off += 12
        vals = []
        for _ in range(count):
            s, off = _read_str(b, off)
            vals.append(s)
        return vals, off
    raise ValueError(f"unsupported KV type {vtype}")


def _dequant_q8_0(raw: bytes, shape: list[int]) -> torch.Tensor:
    """Q8_0 blocks of 32: fp16 scale + 32 int8 -> float32 tensor."""
    n_blocks = len(raw) // 34
    assert n_blocks * 32 == int(np.prod(shape)), f"q8_0 size mismatch {n_blocks*32} vs {shape}"
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    quants = arr[:, 2:].copy().view(np.int8).astype(np.float32)     # [nb, 32]
    blocks = quants * scales
    return torch.from_numpy(blocks.reshape(shape).astype(np.float32))


def read_gguf(path: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Return (metadata dict, {tensor_name: dequantized fp32 tensor})."""
    p = Path(path)
    data = p.read_bytes()
    b = memoryview(data)
    off = 0
    magic = bytes(b[0:4])
    if magic != GGUF_MAGIC:
        raise ValueError(f"not a GGUF file: {p}")
    off = 4
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", b, off)
    off += 20  # u32 version + u64 tensor_count + u64 kv_count
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")
    meta: dict = {}
    for _ in range(kv_count):
        k, off = _read_str(b, off)
        (vtype,) = struct.unpack_from("<I", b, off)
        off += 4
        meta[k], off = _read_value(b, off, vtype)

    tensor_infos = {}
    for _ in range(tensor_count):
        name, off = _read_str(b, off)
        (n_dims,) = struct.unpack_from("<I", b, off)
        off += 4
        dims = list(struct.unpack_from("<" + "Q" * n_dims, b, off))
        off += 8 * n_dims
        (qtype,) = struct.unpack_from("<I", b, off)
        off += 4
        (t_off,) = struct.unpack_from("<Q", b, off)
        off += 8
        tensor_infos[name] = (qtype, list(reversed(dims)), t_off)  # gguf stores reversed

    # data section start: aligned up to 32 from current offset
    data_start = (off + 31) // 32 * 32
    tensors: dict[str, torch.Tensor] = {}
    for name, (qtype, shape, t_off) in tensor_infos.items():
        raw_off = data_start + t_off
        if qtype == GGML_F32:
            nbytes = int(np.prod(shape)) * 4
            arr = np.frombuffer(data, dtype="<f4", count=int(np.prod(shape)), offset=raw_off)
            t = torch.from_numpy(arr.reshape(shape).copy())
        elif qtype == GGML_F16:
            nbytes = int(np.prod(shape)) * 2
            arr = np.frombuffer(data, dtype="<f2", count=int(np.prod(shape)), offset=raw_off)
            t = torch.from_numpy(arr.reshape(shape).astype(np.float32))
        elif qtype == GGML_Q8_0:
            nbytes = (int(np.prod(shape)) // 32) * 34
            t = _dequant_q8_0(data[raw_off : raw_off + nbytes], shape)
        elif qtype == GGML_Q4_K:
            nbytes = (int(np.prod(shape)) // 256) * 144
            import gguf as _gguf
            arr = np.frombuffer(data, dtype=np.uint8, count=nbytes, offset=raw_off)
            t = torch.from_numpy(_gguf.quants.dequantize(arr, _gguf.GGMLQuantizationType.Q4_K)
                                 .reshape(shape).astype(np.float32))
        else:
            raise ValueError(f"tensor {name}: unsupported quant type {qtype}")
        tensors[name] = t
    return meta, tensors
