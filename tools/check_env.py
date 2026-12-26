"""Check the Python environment for YunHui-anime (read-only, installs nothing).

Usage (cloud):   python tools/check_env.py
Exit code: 0 = all required checks pass; 1 = something missing / wrong.

Updated 2026-12-26 (v3).  Verified on this machine:
  * transformers 5.22.2 + huggingface_hub 2.4.0 + tokenizers 0.23.3 work with the
    official Spark code once patch_spark_for_transformers5() is applied
    (maxdiff 0.0 vs transformers 4.57.1 on a tiny Spark model).
  * diffusers 0.43.0 also has AutoencoderKLQwenImage (0.36.0 is the pinned known
    version; 0.43.0 was imported and a tiny VAE encode/decode ran).
  * datasets 5.2.0 + pyarrow 25.0.0 install cleanly next to hub 2.4.0.
So we no longer require downgrades of transformers/hub/tokenizers.
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import sys

# dist name: (module, min_version, required, note)
REQ = {
    "torch": ("torch", "2.10.0", True, "need torch.optim.Muon; cloud measured 2.12.0+rocm7.14.1"),
    "transformers": ("transformers", "4.57.1", True, "5.22.2 OK (use the Spark shim); 4.57.1 also OK"),
    "diffusers": ("diffusers", "0.36.0", True, "need AutoencoderKLQwenImage (0.36 or 0.43 tested)"),
    "safetensors": ("safetensors", "0.4.3", True, ""),
    "huggingface_hub": ("huggingface_hub", "0.34.0", True, "HF_ENDPOINT -> hf-mirror"),
    "tokenizers": ("tokenizers", "0.22.0", True, ""),
    "numpy": ("numpy", "1.26.0", True, ""),
    "pillow": ("PIL", "10.0.0", True, ""),
    "pyyaml": ("yaml", "6.0", True, ""),
    "tqdm": ("tqdm", "4.66.0", True, ""),
    "psutil": ("psutil", "5.9.0", True, ""),
    "datasets": ("datasets", "5.0.0", True, "streaming datasets (5.2.0 tested with hub 2.4)"),
    "requests": ("requests", "2.31.0", True, "HTTP Range reads"),
    "fsspec": ("fsspec", "2023.1.0", True, ""),
    "pyarrow": ("pyarrow", "21.0.0", True, "read metadata parquet"),
    "aiohttp": ("aiohttp", "3.9.0", True, ""),
    "einops": ("einops", "0.8.0", True, ""),
    "accelerate": ("accelerate", "0.33.0", False, ""),
    "gguf": ("gguf", "0.10.0", False, "only for the GGUF backend"),
    "pytest": ("pytest", "7.0.0", False, ""),
}


def parse(v: str) -> tuple:
    out = []
    for x in v.replace("+", ".").split(".")[:4]:
        try:
            out.append(int(x))
        except ValueError:
            break
    return tuple(out) or (0,)


def main() -> int:
    print("python", platform.python_version(), sys.executable)
    try:
        import torch
        print("torch", torch.__version__, "| cuda(ROCm) avail:", torch.cuda.is_available(),
              "| device:", (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"))
        print("  torch.optim.Muon present:", hasattr(torch.optim, "Muon"))
        if torch.cuda.is_available():
            try:
                print("  bf16 supported:", torch.cuda.is_bf16_supported())
            except Exception as e:  # noqa
                print("  bf16 check failed:", e)
            try:
                print("  device props:", torch.cuda.get_device_properties(0).total_memory // (1024**3), "GB VRAM")
            except Exception as e:  # noqa
                print("  props failed:", e)
    except Exception as e:  # noqa
        print("torch import FAILED:", e)

    missing, bad, opt_missing, opt_bad = [], [], [], []
    print("\n%-20s %-14s %-10s %-5s %s" % ("package", "installed", "min", "need", "status"))
    for name, (mod, minv, req, note) in REQ.items():
        try:
            ver = md.version(name)
            status = "ok"
            if parse(ver) < parse(minv):
                status = "TOO OLD"
                (bad if req else opt_bad).append((name, ver, minv))
        except md.PackageNotFoundError:
            try:
                __import__(mod)
                ver, status = "importable", "ok?"
            except Exception:
                ver, status = "-", "MISSING"
                (missing if req else opt_missing).append(name)
        print("%-20s %-14s %-10s %-5s %s%s" % (name, ver[:14], minv, "REQ" if req else "opt", status,
                                               ("  " + note if note else "")))

    # informational version notes (not failures as long as the minimum is met)
    try:
        tv = md.version("transformers")
        if tv != "4.57.1":
            print(f"\n[note] transformers {tv} != 4.57.1; supported via the Spark shim in "
                  f"yunhui_anime/text/spark_hf.py (verified 5.22.2 == 4.57.1 output).")
        dv = md.version("diffusers")
        if parse(dv) not in ((0, 36), (0, 43)):
            print(f"[note] diffusers {dv} untested; known-good 0.36.0 and 0.43.0")
    except Exception:
        pass

    print("\nHF_ENDPOINT =", __import__("os").environ.get("HF_ENDPOINT", "(unset; should be https://hf-mirror.com)"))
    print("required missing:", missing or "none", "| required too old:", bad or "none")
    print("optional missing:", opt_missing or "none", "| optional too old:", opt_bad or "none")
    if missing or bad:
        print("\ninstall:")
        print('  python -m pip install "diffusers==0.36.0" "datasets==5.2.0" "pyarrow>=24"')
    return 1 if (missing or bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
