"""Q4_K_M-compatible block quantizer (port of llama.cpp ggml-quants.c quantize_row_q4_K_ref).

Layout per 256-element block (144 bytes, GGMLQuantizationType.Q4_K = 12):
    d: fp16 (2B), dmin: fp16 (2B), scales: 12B packed 8x(6-bit scale, 6-bit min), qs: 128B nibbles
Fully compatible with ComfyUI-GGUF's dequantize_blocks_Q4_K and llama.cpp.
No quality-loss claims (Q4_K_M is not in our parity gate); Q8_0 is the gated format.
"""
from __future__ import annotations

import numpy as np

QK_K = 256


def _nearest_int(x: np.ndarray) -> np.ndarray:
    return np.rint(x).astype(np.int32)


def _make_qkx2_quants(x: np.ndarray, weights: np.ndarray, nmax: int = 15,
                      rmin: float = -1.0, rdelta: float = 0.1, nstep: int = 20,
                      Laux: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    n = len(x)
    min_v = float(x.min())
    max_v = float(x.max())
    sum_w = float(weights.sum())
    sum_x = float((weights * x).sum())
    if min_v > 0:
        min_v = 0.0
    if max_v == min_v:
        return 0.0, -min_v, np.zeros(n, dtype=np.uint8)
    iscale = nmax / (max_v - min_v)
    scale = 1.0 / iscale
    L = np.clip(_nearest_int(iscale * (x - min_v)), 0, nmax).astype(np.uint8)
    diff = scale * L.astype(np.float32) + min_v - x
    best_error = float((weights * diff * diff).sum())
    Laux = L.copy()
    for is_ in range(nstep + 1):
        iscale = (rmin + rdelta * is_ + nmax) / (max_v - min_v)
        Laux[:] = np.clip(_nearest_int(iscale * (x - min_v)), 0, nmax)
        sum_l = float((weights * Laux).sum())
        sum_l2 = float((weights * Laux.astype(np.float32) ** 2).sum())
        sum_xl = float((weights * Laux * x).sum())
        D = sum_w * sum_l2 - sum_l * sum_l
        if D > 0:
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
            if this_min > 0:
                this_min = 0.0
                this_scale = sum_xl / sum_l2
            diff = this_scale * Laux.astype(np.float32) + this_min - x
            cur_error = float((weights * diff * diff).sum())
            if cur_error < best_error:
                L[:] = Laux
                best_error = cur_error
                scale = this_scale
                min_v = this_min
    return float(scale), float(-min_v), L


def _get_scale_min_k4(j: int, q: np.ndarray) -> tuple[int, int]:
    if j < 4:
        return int(q[j] & 63), int(q[j + 4] & 63)
    return int((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)),            int((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4))


def quantize_q4_k(w: np.ndarray) -> bytes:
    """Quantize a flat float32 array (len % 256 == 0) into Q4_K blocks."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    assert len(w) % QK_K == 0, "Q4_K requires numel % 256 == 0"
    nb = len(w) // QK_K
    out = bytearray(nb * 144)
    Laux = np.zeros(32, dtype=np.uint8)
    weights = np.zeros(32, dtype=np.float32)
    scales = np.zeros(8, dtype=np.float32)
    mins = np.zeros(8, dtype=np.float32)
    L = np.zeros(QK_K, dtype=np.uint8)

    for i in range(nb):
        x = w[i * QK_K : (i + 1) * QK_K]
        max_scale = max_min = 0.0
        for j in range(8):
            sub = x[32 * j : 32 * (j + 1)]
            av_x = float(np.sqrt(np.mean(sub * sub)))
            weights[:] = av_x + np.abs(sub)
            sc, mn, L[32 * j : 32 * (j + 1)] = _make_qkx2_quants(sub, weights, Laux=Laux)
            scales[j], mins[j] = sc, mn
            max_scale = max(max_scale, sc)
            max_min = max(max_min, mn)
        inv_scale = 63.0 / max_scale if max_scale > 0 else 0.0
        inv_min = 63.0 / max_min if max_min > 0 else 0.0
        qscales = bytearray(12)
        for j in range(8):
            ls = min(63, int(np.rint(inv_scale * scales[j])))
            lm = min(63, int(np.rint(inv_min * mins[j])))
            if j < 4:
                qscales[j] = ls
                qscales[j + 4] = lm
            else:
                qscales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4)
                qscales[j - 4] = (qscales[j - 4] | ((ls >> 4) << 6)) & 0xFF
                qscales[j + 0] = (qscales[j + 0] | ((lm >> 4) << 6)) & 0xFF
        d = np.float16(max_scale / 63.0).tobytes()
        dmin = np.float16(max_min / 63.0).tobytes()
        d_f = float(np.frombuffer(d, dtype=np.float16)[0])
        dm_f = float(np.frombuffer(dmin, dtype=np.float16)[0])
        for j in range(8):
            sc, m = _get_scale_min_k4(j, qscales)
            dd = d_f * sc
            if not dd:
                continue
            dm = dm_f * m
            sub = x[32 * j : 32 * (j + 1)]
            l = np.clip(_nearest_int((sub + dm) / dd), 0, 15).astype(np.uint8)
            L[32 * j : 32 * (j + 1)] = l
        qs = bytearray(128)
        for j in range(0, QK_K, 64):
            for l in range(32):
                qs[l + (j // 64) * 32] = int(L[j + l] | (L[j + l + 32] << 4))
        off = i * 144
        out[off : off + 2] = d
        out[off + 2 : off + 4] = dmin
        out[off + 4 : off + 16] = qscales
        out[off + 16 : off + 144] = qs
    return bytes(out)
