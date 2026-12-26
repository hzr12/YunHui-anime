"""Implementation of the YunHui-anime ComfyUI nodes.

All ComfyUI-specific glue is here; the model math is imported from the yunhui_anime
package (repo root `src/` is added to sys.path if the package is not installed).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

# make `yunhui_anime` importable whether installed, vendored, or run from the repo
_REPO_ROOT = Path(__file__).resolve().parents[2]  # comfy/ComfyUI-YunHui-anime/nodes_impl.py -> repo root
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path and (_SRC / "yunhui_anime").exists():
    sys.path.insert(0, str(_SRC))

from yunhui_anime.models.dit import YunHuiDiT, DiTConfig  # noqa: E402
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig  # noqa: E402
from yunhui_anime.pipelines.sampler import YunHuiPipeline  # noqa: E402


def _models_dir(*parts) -> Path:
    # ComfyUI layout: <ComfyUI>/models/... ; fall back to ./models next to the pack
    env = os.environ.get("COMFYUI_MODELS")
    base = Path(env) if env else Path(os.getcwd()) / "models"
    p = base.joinpath(*parts)
    if p.exists():
        return p
    # export layout: <dir>/YunHui-anime-vX.safetensors at top level (no diffusion_models/)
    if str(parts[0]) == "diffusion_models":
        alt = base.joinpath(*parts[1:])
        if alt.exists():
            return alt
    fallback = Path(__file__).resolve().parent.parent.parent / "models" / Path(*parts)
    if fallback.exists():
        return fallback
    return p


def _load_dit_state(path: Path) -> tuple[YunHuiDiT, SparkTextAdapter, dict]:
    from safetensors.torch import load_file
    sd = load_file(str(path))
    meta = {}
    try:
        with open(path.with_suffix(".json"), encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        pass
    dit_cfg = DiTConfig.from_dict(meta.get("dit", {}))
    ad_cfg = TextAdapterConfig.from_dict(meta.get("adapter", {}))
    dit = YunHuiDiT(dit_cfg)
    ad = SparkTextAdapter(ad_cfg)
    dit_sd = {k[4:]: v for k, v in sd.items() if k.startswith("dit.")}
    ad_sd = {k[8:]: v for k, v in sd.items() if k.startswith("adapter.")}
    missing_d = dit.load_state_dict(dit_sd, strict=False)
    missing_a = ad.load_state_dict(ad_sd, strict=False)
    if missing_d.missing_keys or missing_a.missing_keys:
        print(f"[YunHuiAnimeLoader] missing keys dit={len(missing_d.missing_keys)} "
              f"adapter={len(missing_a.missing_keys)}")
    dit.eval()
    ad.eval()
    return dit, ad, meta


class YunHuiAnimeLoader:
    """Load YunHui-anime DiT (single bf16 safetensors + adapter) into a pipeline object."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (["YunHui-anime-v0.1.safetensors"],),
                "dtype": (["bf16", "fp32"],),
            }
        }

    RETURN_TYPES = ("YUNHUI_MODEL", "YUNHUI_CLIP")
    RETURN_NAMES = ("model", "adapter")
    FUNCTION = "load"
    CATEGORY = "YunHui-anime"

    def load(self, model_name: str, dtype: str):
        path = _models_dir("diffusion_models", model_name)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        dit, ad, meta = _load_dit_state(path)
        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        dit = dit.to(torch_dtype)
        ad = ad.to(torch_dtype)
        return ({"dit": dit, "meta": meta, "dtype": torch_dtype},
                {"adapter": ad})


class YunHuiAnimeSparkEncode:
    """Encode a prompt with the frozen Spark text encoder + trained adapter."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "adapter": ("YUNHUI_CLIP",),
                "text": ("STRING", {"multiline": True, "default": ""}),
                "backend": (["safetensors", "gguf"],),
                "max_tokens": ("INT", {"default": 64, "min": 8, "max": 128}),
            }
        }

    RETURN_TYPES = ("YUNHUI_CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "YunHui-anime"

    def encode(self, adapter, text, backend, max_tokens):
        # lazily build the Spark backend (safetensors now; gguf via llama.cpp later)
        cache = adapter.setdefault("_spark_cache", {})
        key = (backend, max_tokens)
        if key not in cache:
            if backend == "safetensors":
                from yunhui_anime.text.spark_hf import SparkHFBackend
                spark = SparkHFBackend(device="cpu", dtype=torch.bfloat16, max_length=max_tokens)
            else:
                from yunhui_anime.text.spark_gguf import SparkGGUFBackend  # implemented later
                spark = SparkGGUFBackend(max_tokens=max_tokens)
            cache[key] = spark
        spark = cache[key]
        hidden, mask = spark.encode_texts([text if text.strip() else ""], max_length=max_tokens)
        ctx = adapter["adapter"](hidden, mask.bool())
        return ({"context": ctx, "mask": mask.bool()},)


class YunHuiAnimeFlowSampler:
    """Flow-matching Euler sampler (T2I; I2I by passing a latent + strength)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("YUNHUI_MODEL",),
                "conditioning": ("YUNHUI_CONDITIONING",),
                "width": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64}),
                "height": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "shift": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 6.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "YunHui-anime"

    def sample(self, model, conditioning, width, height, steps, cfg, shift, seed, strength, latent=None):
        dit = model["dit"]
        dtype = model["dtype"]
        ctx = conditioning["context"].to(dtype)
        mask = conditioning["mask"]

        h8, w8 = (height // 16) * 8, (width // 16) * 8
        gen = torch.Generator().manual_seed(seed)

        z0_source = None
        if latent is not None and strength < 1.0:
            z0_source = latent["samples"].to(dtype)
            h8, w8 = z0_source.shape[-2], z0_source.shape[-1]  # I2I keeps the source latent size
        noise = torch.randn(1, 16, h8, w8, generator=gen).to(dtype)

        x = self._sample(dit, noise, ctx, mask, steps, shift, seed,
                         t_start=strength, cfg=cfg, z0_source=z0_source)
        return ({"samples": x},)

    @torch.no_grad()
    def _sample(self, dit, noise, ctx, mask, steps, shift, seed, t_start=1.0, cfg=4.0,
                z0_source=None):
        from yunhui_anime.train.flow_loss import sample_inference_timesteps
        x = noise if z0_source is None else (1.0 - t_start) * z0_source + t_start * noise
        ts = sample_inference_timesteps(steps, x.device, shift=shift, t_start=t_start)
        b = x.shape[0]
        for i in range(steps):
            t = ts[i].expand(b)
            v = dit(x, t, ctx, mask)
            if cfg > 1.0:
                # negative prompt = empty context: reuse zeroed ctx
                ctx_u = torch.zeros_like(ctx)
                mask_u = torch.zeros_like(mask)
                v_u = dit(x, t, ctx_u, mask_u)
                v = v_u + cfg * (v - v_u)
            x = x + v * (ts[i + 1] - ts[i])
        return x
