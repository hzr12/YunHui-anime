"""Count YunHui-anime trainable parameters (meta device, no allocation).

Usage:  python tools/count_params.py
Asserts: 1.5e9 <= trainable <= 2.0e9 (DiT + adapter, excluding frozen Spark/VAE).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from yunhui_anime.models.dit import YunHuiDiT, DiTConfig  # noqa: E402
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig  # noqa: E402


def main():
    with torch.device("meta"):
        dit = YunHuiDiT(DiTConfig())
        adapter = SparkTextAdapter(TextAdapterConfig())
    n_dit = sum(p.numel() for p in dit.parameters())
    n_ad = sum(p.numel() for p in adapter.parameters())
    total = n_dit + n_ad
    print(f"YunHui-anime  DiT: {n_dit/1e9:.4f} B   adapter: {n_ad/1e6:.1f} M   total: {total/1e9:.4f} B")
    ok = 1.5e9 <= total <= 2.0e9
    print("within 1.5-2.0B:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
