"""Export a trained YunHui-anime checkpoint to ComfyUI single-file format.

Reads ckpt-{step}/model.safetensors (dit.* / adapter.* keys) and writes:
    <out>/YunHui-anime-v{ver}.safetensors   (bf16, dit.* + adapter.* keys)
    <out>/YunHui-anime-v{ver}.json          (DiT/adapter config metadata)

Usage:
    python tools/export_comfy.py --ckpt out/run/ckpt-1000 --out ComfyUI-out --version 0.1
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetensors.torch import load_file, save_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint dir with model.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    sd = load_file(str(ckpt / "model.safetensors"))
    dit_keys = [k for k in sd if k.startswith("dit.")]
    ad_keys = [k for k in sd if k.startswith("adapter.")]
    if not dit_keys or not ad_keys:
        raise SystemExit(f"checkpoint missing dit./adapter. keys: dit={len(dit_keys)} adapter={len(ad_keys)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bf16 = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
    name = f"YunHui-anime-v{args.version}"
    save_file(bf16, str(out / f"{name}.safetensors"))

    # config: read from trainer_state.json extra or a config.json beside ckpt
    meta = {}
    for cand in ("config.json", "meta.json"):
        p = ckpt / cand
        if p.exists():
            meta = json.loads(p.read_text(encoding="utf-8"))
            break
    cfg = meta.get("extra", meta)
    (out / f"{name}.json").write_text(json.dumps({
        "model_name": "YunHui-anime",
        "version": args.version,
        "dit": cfg.get("dit", {}),
        "adapter": cfg.get("adapter", {}),
        "source_step": cfg.get("step", None),
        "format": "yunhui-anime/comfy-single-file-v1",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"exported {out / (name + '.safetensors')} ({len(dit_keys)} dit keys, {len(ad_keys)} adapter keys)")


import torch  # noqa: E402

if __name__ == "__main__":
    main()
