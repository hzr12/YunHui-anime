"""Vectorized Q4_K block quantizer (port of llama.cpp quantize_row_q4_K_ref).

Layout per 256-element block (144 bytes, GGML_Q4_K = 12):
  d: fp16 (2B), dmin: fp16 (2B), scales: 12B packed 8x(6-bit scale, 6-bit min), qs: 128B nibbles
Fully compatible with ComfyUI-GGUF's dequantize_blocks_Q4_K and gguf-py.
Processes all blocks of a tensor simultaneously with NumPy -> ~100x faster than
the scalar Python loop (1.6B weights in ~20s instead of >10min).
"""
from __future__ import annotations

import numpy as np

QK_K = 256
NMAX = 15
RMIN, RDELTA, NSTEP = -1.0, 0.1, 20


def _make_qkx2_quants(x: np.ndarray, weights: np.ndarray):
    """x, weights: [nb, 32]. Returns scale [nb], min [nb], L [nb, 32] uint8."""
    if x.shape[0] > 8192:
        sc, mn, L = [], [], []
        for i in range(0, x.shape[0], 8192):
            a, b, c = _make_qkx2_quants(x[i:i+8192], weights[i:i+8192])
            sc.append(a); mn.append(b); L.append(c)
        return np.concatenate(sc), np.concatenate(mn), np.concatenate(L, axis=0)
    nb = x.shape[0]
    lo = x.min(axis=1)
    hi = x.max(axis=1)
    sw = weights.sum(axis=1)                       # [nb]
    sx = (weights * x).sum(axis=1)                  # [nb]
    lo = np.minimum(lo, 0.0)
    same = hi == lo
    iscale = np.where(same, 1.0, NMAX / np.maximum(hi - lo, 1e-30))  # [nb]
    scale = 1.0 / iscale
    L = np.clip(np.rint((x - lo[:, None]) * iscale[:, None]), 0, NMAX).astype(np.float32)
    diff = scale[:, None] * L + lo[:, None] - x
    best_err = (weights * diff * diff).sum(axis=1)
    best_scale, best_min, best_L = scale, lo, L.astype(np.uint8)

    for s in range(NSTEP + 1):
        is_ = (RMIN + RDELTA * s + NMAX) / np.maximum(hi - lo, 1e-30)
        cand = np.clip(np.rint((x - lo[:, None]) * is_[:, None]), 0, NMAX).astype(np.float32)
        sl = (weights * cand).sum(axis=1)
        sl2 = (weights * cand * cand).sum(axis=1)
        sxl = (weights * cand * x).sum(axis=1)
        D = sw * sl2 - sl * sl
        valid = (D > 0) & (~same)
        D_safe = np.where(valid, D, 1.0)
        ts = np.where(valid, (sw * sxl - sx * sl) / D_safe, 0.0)
        tm = np.where(valid, (sl2 * sx - sl * sxl) / D_safe, 0.0)
        tm = np.minimum(tm, 0.0)
        sl_pos = np.where(tm == 0.0, sl, 1.0)
        ts = np.where(tm == 0.0, sxl / sl_pos, ts)
        d2 = ts[:, None] * cand + tm[:, None] - x
        cur_err = (weights * d2 * d2).sum(axis=1)
        better = valid & (cur_err < best_err)
        best_err = np.where(better, cur_err, best_err)
        best_scale = np.where(better, ts, best_scale)
        best_min = np.where(better, tm, best_min)
        best_L = np.where(better[:, None], cand, best_L).astype(np.uint8)
    return best_scale, -best_min, best_L


def quantize_q4_k(w: np.ndarray) -> bytes:
    """Quantize a flat float32 array (numel % 256 == 0) into Q4_K blocks."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    assert w.size % QK_K == 0, "Q4_K requires numel % 256 == 0"
    nb = w.size // QK_K
    x = w.reshape(nb, 8, 32)                     # [nb, 8 sub, 32]
    av_x = np.sqrt(np.mean(x * x, axis=2, keepdims=True))
    weights = np.broadcast_to(av_x + np.abs(x), x.shape).astype(np.float32)

    sc, mn, L = _make_qkx2_quants(x.reshape(nb * 8, 32), weights.reshape(nb * 8, 32))
    sc = sc.reshape(nb, 8)
    mn = mn.reshape(nb, 8)
    L = L.reshape(nb, 8, 32)

    max_scale = sc.max(axis=1)                    # [nb]
    max_min = mn.max(axis=1)
    inv_scale = np.where(max_scale > 0, 63.0 / np.maximum(max_scale, 1e-30), 0.0)
    inv_min = np.where(max_min > 0, 63.0 / np.maximum(max_min, 1e-30), 0.0)
    ls = np.clip(np.rint(sc * inv_scale[:, None]), 0, 63).astype(np.int64)
    lm = np.clip(np.rint(mn * inv_min[:, None]), 0, 63).astype(np.int64)
    qscales = np.zeros((nb, 12), dtype=np.uint8)
    j = np.arange(8)
    low = j < 4
    qscales[:, j[low]] = ls[:, j[low]].astype(np.uint8)
    qscales[:, j[low] + 4] = lm[:, j[low]].astype(np.uint8)
    hi = ~low
    jh = j[hi]
    qscales[:, jh + 4] = ((ls[:, jh] & 0xF) | ((lm[:, jh] & 0xF) << 4)).astype(np.uint8)
    qscales[:, jh - 4] = ((qscales[:, jh - 4].astype(np.int64) | ((ls[:, jh] >> 4) << 6)) & 0xFF).astype(np.uint8)
    qscales[:, jh] = ((qscales[:, jh].astype(np.int64) | ((lm[:, jh] >> 4) << 6)) & 0xFF).astype(np.uint8)

    d = (max_scale / 63.0).astype(np.float16)
    dmin = (max_min / 63.0).astype(np.float16)
    d_f = d.astype(np.float32)[:, None]                # [nb, 1]
    dm_f = dmin.astype(np.float32)[:, None]

    # Decode scale/min for every sub-block (vectorized get_scale_min_k4)
    sc_d = np.zeros((nb, 8), dtype=np.float32)
    mn_d = np.zeros((nb, 8), dtype=np.float32)
    q = qscales.astype(np.int64)
    sc_d[:, j[low]] = q[:, j[low]] & 63
    mn_d[:, j[low]] = q[:, j[low] + 4] & 63
    sc_d[:, jh] = (q[:, jh + 4] & 0xF) | ((q[:, jh - 4] >> 6) << 4)
    mn_d[:, jh] = (q[:, jh + 4] >> 4) | ((q[:, jh] >> 6) << 4)

    dd = d_f * sc_d                                    # [nb, 8]
    dm = dm_f * mn_d
    safe = np.maximum(dd, 1e-30)
    L2 = np.clip(np.rint((x + dm[:, :, None]) / safe[:, :, None]), 0, 15).astype(np.uint8)
    L2p = L2.reshape(nb, 4, 2, 32)
    packed = (L2p[:, :, 0, :] | (L2p[:, :, 1, :] << 4)).reshape(nb, 128).astype(np.uint8)

    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = qscales
    out[:, 16:144] = packed
    return out.tobytes()
