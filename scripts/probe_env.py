"""Probe the cloud GPU (ROCm) environment for YunHui-anime.

Run on the AMD W7900D machine:
    python scripts/probe_env.py
Checks: torch/ROCm device, bf16, SDPA backends, a tiny Muon step (bf16 Newton-Schulz),
YunHuiDiT forward/backward at 256/512/1024 token settings (small depth by default),
peak memory and rough step time.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402


def probe_device():
    print("python", sys.version.split()[0], sys.executable)
    print("torch", torch.__version__, "hip:", getattr(torch.version, "hip", None), "cuda:", getattr(torch.version, "cuda", None))
    print("cuda(ROCm) available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        return
    print("device:", torch.cuda.get_device_name(0))
    p = torch.cuda.get_device_properties(0)
    print("total mem GiB:", round(p.total_memory / 2**30, 2), "multi_processor_count:", p.multi_processor_count)
    try:
        print("bf16 supported:", torch.cuda.is_bf16_supported())
    except Exception as e:
        print("bf16 check failed:", e)
    print("optim.Muon:", hasattr(torch.optim, "Muon"))


def probe_sdpa():
    if not torch.cuda.is_available():
        return
    q = torch.randn(1, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
    for name in ("flash", "mem_efficient", "math"):
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            enum = {"flash": SDPBackend.FLASH_ATTENTION, "mem_efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}[name]
            with sdpa_kernel(enum):
                t0 = time.perf_counter()
                o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
                torch.cuda.synchronize()
                print(f"sdpa {name}: OK {time.perf_counter()-t0:.3f}s {tuple(o.shape)}")
        except Exception as e:
            print(f"sdpa {name}: FAIL {type(e).__name__}: {str(e)[:120]}")


def probe_muon():
    if not torch.cuda.is_available() or not hasattr(torch.optim, "Muon"):
        return
    try:
        w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        opt = torch.optim.Muon([w], lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True,
                               ns_steps=5, adjust_lr_fn="match_rms_adamw")
        loss = (w.float() ** 2).mean()
        loss.backward()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        print(f"muon step OK {time.perf_counter()-t0:.3f}s  dtype={w.dtype}")
    except Exception as e:
        print("muon step FAIL:", type(e).__name__, str(e)[:200])


def probe_dit(tokens_per_sample: int, batch: int, depth: int = 2, d: int = 512):
    if not torch.cuda.is_available():
        return
    try:
        from yunhui_anime.models.dit import YunHuiDiT, DiTConfig
        cfg = DiTConfig(hidden_size=d, depth=depth, num_heads=d // 64, mlp_hidden=d * 3,
                        context_dim=d, adaln_hidden=64, gradient_checkpointing=False)
        m = YunHuiDiT(cfg).cuda().to(torch.bfloat16)
        # tokens_per_sample = patches = (H/16)*(W/16) assuming square -> h8 = sqrt(tok)*2
        side = int(round((tokens_per_sample ** 0.5) * 4))  # latent side: tok = (side/2)^2 -> side = 2*sqrt(tok)
        side = max(16, side)
        x = torch.randn(batch, 16, side, side, device="cuda", dtype=torch.bfloat16)
        t = torch.rand(batch, device="cuda", dtype=torch.float32)
        ctx = torch.randn(batch, 16, d, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(batch, 16, device="cuda", dtype=torch.bool)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        v = m(x, t, ctx, mask)
        loss = v.float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        print(f"dit d={d} depth={depth} tokens={tokens_per_sample} batch={batch}: OK {time.perf_counter()-t0:.2f}s "
              f"peak mem GiB={torch.cuda.max_memory_allocated()/2**30:.2f}")
    except Exception as e:
        print("dit probe FAIL:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-heavy", action="store_true")
    args = ap.parse_args()
    print("disk free GiB:", round(shutil.disk_usage(".").free / 2**30, 1), "cwd:", Path.cwd())
    probe_device()
    probe_sdpa()
    probe_muon()
    if not args.skip_heavy and torch.cuda.is_available():
        for tok in (256, 1024, 4096):
            probe_dit(tok, 1)
