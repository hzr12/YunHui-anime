"""Quick probe: does the official Spark model work in this environment?

Run this on the cloud machine (transformers 5.22.2):
    python tools/probe_shim.py
It loads the *actual* XHToken/Spark-X2.6-1.7B model config/tokenizer via HF (hf-mirror),
applies yunhui_anime.text.spark_hf.patch_spark_for_transformers5, and runs a short forward.
Requires the HF token only for gated (not needed for Spark; public repo).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402


def main():
    from yunhui_anime.text.spark_hf import SparkHFBackend
    backend = SparkHFBackend(device="cpu", dtype=torch.float32)
    print("loaded", backend.model_id, "hidden", backend.hidden_size, "tf5 shim:", backend.used_tf5_shim)
    hidden, mask = backend.encode_texts(["a cute girl with red hair, smile", "银发少女，蓝色眼睛"])
    print("hidden", tuple(hidden.shape), hidden.dtype, "mask", tuple(mask.shape))
    assert hidden.shape[-1] == 2048
    print("OK")


if __name__ == "__main__":
    main()
