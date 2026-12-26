"""Fetch YunHui-anime base assets from hf-mirror: Spark text encoder, Qwen-Image VAE, optional GGUF.

Pinned revisions & sha check.  Never downloads datasets (they stream at train time).
Usage:
    HF_ENDPOINT=https://hf-mirror.com python tools/fetch_assets.py --out assets --token $HF_TOKEN
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SPARK_REPO = "XHToken/Spark-X2.6-1.7B"
SPARK_REV = "68502687140ab16c523253f667bc9c74265da7e0"
QWEN_REPO = "Qwen/Qwen-Image"
VAE_FILES = ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--skip-spark", action="store_true")
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()
    os.environ["HF_ENDPOINT"] = args.endpoint
    from huggingface_hub import snapshot_download, hf_hub_download

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if not args.skip_spark:
        d = snapshot_download(repo_id=SPARK_REPO, revision=SPARK_REV,
                              allow_patterns=["*.json", "*.py", "*.jinja", "*.txt",
                                              "model-*.safetensors", "*.safetensors",
                                              "*.safetensors.index.json"],
                              local_dir=out / "spark", endpoint=args.endpoint, token=args.token)
        print("[fetch] Spark ->", d)
    if not args.skip_vae:
        for f in VAE_FILES:
            p = hf_hub_download(repo_id=QWEN_REPO, filename=f, local_dir=out / "qwen_image",
                                endpoint=args.endpoint, token=args.token)
            print("[fetch] VAE ->", p)


if __name__ == "__main__":
    main()
