"""Export a trained YunHui-anime checkpoint to ComfyUI-GGUF compatible .gguf.

Thin CLI over yunhui_anime.export.gguf_export. See that module for details.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yunhui_anime.export.gguf_export import export_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q8_0", choices=["f32", "f16", "q8_0", "q4_k_m"])
    args = ap.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out), args.quant)


if __name__ == "__main__":
    main()
