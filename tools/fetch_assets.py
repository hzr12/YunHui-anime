"""Fetch YunHui-anime frozen base assets: Spark text encoder, Qwen-Image VAE.

Two backends (verified identical file sizes on both):
  * modelscope (default): https://modelscope.cn/models/{XHToken/Spark-X2.6-1.7B,Qwen/Qwen-Image}
  * hf / hf-mirror: HF_ENDPOINT=https://hf-mirror.com python tools/fetch_assets.py --backend hf

Pinned HF revision for Spark is kept for reproducibility; ModelScope uses master.
Never downloads training datasets (those stream at train time).

Usage:
  python tools/fetch_assets.py --out assets
  python tools/fetch_assets.py --out assets --backend hf
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

SPARK_REPO = "XHToken/Spark-X2.6-1.7B"
SPARK_REV = "68502687140ab16c523253f667bc9c74265da7e0"
QWEN_REPO = "Qwen/Qwen-Image"
VAE_FILES = ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]

SPARK_PATTERNS = ["*.json", "*.py", "*.jinja", "*.txt",
                  "model-*.safetensors", "*.safetensors",
                  "*.safetensors.index.json"]


def fetch_modelscope(out: Path, skip_spark: bool, skip_vae: bool):
    import inspect
    from modelscope import snapshot_download
    endpoint = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn")
    kw = {"endpoint": endpoint} if "endpoint" in inspect.signature(snapshot_download).parameters else {}
    if "revision" in inspect.signature(snapshot_download).parameters and "revision" not in kw:
        pass
    if not skip_spark:
        d = snapshot_download(model_id=SPARK_REPO, allow_patterns=SPARK_PATTERNS,
                              local_dir=str(out / "spark"), **kw)
        print("[fetch:ms] Spark ->", d, flush=True)
    if not skip_vae:
        d = snapshot_download(model_id=QWEN_REPO,
                              allow_patterns=["vae/config.json", "vae/diffusion_pytorch_model.safetensors"],
                              local_dir=str(out / "qwen_image"), **kw)
        print("[fetch:ms] VAE ->", d, flush=True)
        src = out / "qwen_image" / "vae"
        assert (src / "config.json").exists() and (src / "diffusion_pytorch_model.safetensors").exists(), \
            f"VAE files missing under {src}"


def fetch_hf(out: Path, endpoint: str, token: str | None, skip_spark: bool, skip_vae: bool):
    os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import snapshot_download, hf_hub_download
    if not skip_spark:
        d = snapshot_download(repo_id=SPARK_REPO, revision=SPARK_REV,
                              allow_patterns=SPARK_PATTERNS,
                              local_dir=str(out / "spark"), endpoint=endpoint, token=token)
        print("[fetch:hf] Spark ->", d, flush=True)
    if not skip_vae:
        for f in VAE_FILES:
            p = hf_hub_download(repo_id=QWEN_REPO, filename=f, local_dir=str(out / "qwen_image"),
                                endpoint=endpoint, token=token)
            print("[fetch:hf] VAE ->", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    ap.add_argument("--backend", choices=["modelscope", "hf"], default="modelscope")
    ap.add_argument("--token", default=None, help="optional: HF token for hf backend; MS public assets need none")
    ap.add_argument("--endpoint", default=None, help="override endpoint (HF_ENDPOINT / MODELSCOPE_ENDPOINT)")
    ap.add_argument("--skip-spark", action="store_true")
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.backend == "modelscope":
        if args.endpoint:
            os.environ["MODELSCOPE_ENDPOINT"] = args.endpoint
        fetch_modelscope(out, args.skip_spark, args.skip_vae)
    else:
        endpoint = args.endpoint or os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
        fetch_hf(out, endpoint, args.token, args.skip_spark, args.skip_vae)


if __name__ == "__main__":
    main()
