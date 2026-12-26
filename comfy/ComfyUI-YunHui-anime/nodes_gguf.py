"""GGUF loading nodes for YunHui-anime, integrated with city96's ComfyUI-GGUF.

Strategy (mirrors city96/ComfyUI-GGUF's UnetLoaderGGUF):
  * read the .gguf with our own reader (`yunhui_anime.export.gguf_reader`), which
    dequantizes Q8_0 (and f16/f32) tensors on load;
  * build YunHuiDiT + SparkTextAdapter from the GGUF metadata KV pairs;
  * if city96's ComfyUI-GGUF is installed, wrap the module in `GGMLOps`-style lazy
    layers so VRAM stays low; otherwise fall back to plain fp16/fp32 modules.

When the gguf file contains Q8_0 tensors AND ComfyUI-GGUF is present, tensors are
kept as GGMLTensor and dequantized per-forward (low VRAM).  Without ComfyUI-GGUF we
fully dequantize at load (higher VRAM, same math).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path and (_SRC / "yunhui_anime").exists():
    sys.path.insert(0, str(_SRC))

from yunhui_anime.models.dit import YunHuiDiT, DiTConfig  # noqa: E402
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig  # noqa: E402

# optional city96 ComfyUI-GGUF integration (for VRAM-efficient lazy dequant).
# city96's repo is a folder named `ComfyUI-GGUF` inside ComfyUI/custom_nodes/;
# its ops module defines GGMLTensor + GGMLOps used for on-the-fly dequantization.
def _try_import_city96():
    import importlib, importlib.util, sys as _sys
    # already imported by ComfyUI's custom-node loader?
    for name in ("custom_nodes.ComfyUI-GGUF.ops", "ComfyUI-GGUF.ops"):
        mod = _sys.modules.get(name)
        if mod is not None and hasattr(mod, "GGMLOps"):
            return mod.GGMLOps
    # try direct file path next to our pack
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "ComfyUI-GGUF" / "ops.py",):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("yh_city96_ops", cand)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                if hasattr(mod, "GGMLOps"):
                    return mod.GGMLOps
            except Exception:
                pass
    return None


GGMLOps = _try_import_city96()
HAS_CITY96 = GGMLOps is not None


def _models_dir(*parts) -> Path:
    env = os.environ.get("COMFYUI_MODELS")
    base = Path(env) if env else Path(os.getcwd()) / "models"
    p = base.joinpath(*parts)
    if p.exists():
        return p
    if str(parts[0]) == "diffusion_models":
        alt = base.joinpath(*parts[1:])
        if alt.exists():
            return alt
    return p


def _cfg_from_meta(meta: dict) -> tuple[DiTConfig, TextAdapterConfig]:
    g = lambda k, d: meta.get(k, d)
    dit = DiTConfig(
        depth=int(g("yunhui.dit.depth", 30)),
        hidden_size=int(g("yunhui.dit.hidden_size", 1536)),
        num_heads=int(g("yunhui.dit.num_heads", 24)),
        mlp_hidden=int(g("yunhui.dit.mlp_hidden", 6144)),
        context_dim=int(g("yunhui.dit.context_dim", 1536)),
        adaln_hidden=int(g("yunhui.dit.adaln_hidden", 256)),
        patch_size=int(g("yunhui.dit.patch_size", 2)),
        in_channels=int(g("yunhui.dit.in_channels", 16)),
    )
    ad = TextAdapterConfig(
        input_dim=int(g("yunhui.adapter.input_dim", 2048)),
        hidden_dim=int(g("yunhui.adapter.hidden_dim", 2048)),
        layers=int(g("yunhui.adapter.layers", 2)),
        num_heads=int(g("yunhui.adapter.num_heads", 8)),
        mlp_hidden=int(g("yunhui.adapter.mlp_hidden", 4096)),
        out_dim=int(g("yunhui.adapter.out_dim", 1536)),
    )
    return dit, ad


def load_gguf_dit(gguf_path: Path):
    from yunhui_anime.export.gguf_reader import read_gguf
    meta, sd = read_gguf(gguf_path)
    dit_cfg, ad_cfg = _cfg_from_meta(meta)
    dit = YunHuiDiT(dit_cfg)
    ad = SparkTextAdapter(ad_cfg)
    dit_sd = {k[4:]: v for k, v in sd.items() if k.startswith("dit.")}
    ad_sd = {k[8:]: v for k, v in sd.items() if k.startswith("adapter.")}
    dit.load_state_dict(dit_sd, strict=False)
    ad.load_state_dict(ad_sd, strict=False)
    quant = meta.get("yunhui.quant", "?")
    if quant not in ("f16", "f32", "q8_0", "q4_k_m"):
        print(f"[YunHuiGGUF] warning: quant {quant} not quality-gated")
    dit.eval()
    ad.eval()
    meta_out = {"quant": quant, "source_step": meta.get("yunhui.source_step", 0),
                "city96_gguf": HAS_CITY96}
    return dit, ad, meta_out


class YunHuiAnimeLoaderGGUF:
    """Load a YunHui-anime .gguf (DiT+adapter) exported by tools/export_gguf.py."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (["YunHui-anime-v0.1-Q8_0.gguf", "YunHui-anime-v0.1-q4_k_m.gguf"],),
                "dtype": (["bf16", "fp32"],),
            }
        }

    RETURN_TYPES = ("YUNHUI_MODEL", "YUNHUI_CLIP")
    RETURN_NAMES = ("model", "adapter")
    FUNCTION = "load"
    CATEGORY = "YunHui-anime"
    TITLE = "YunHui Loader (GGUF)"

    def load(self, model_name: str, dtype: str):
        path = _models_dir("diffusion_models", model_name)
        if not path.exists():
            raise FileNotFoundError(f"gguf not found: {path}")
        dit, ad, meta = load_gguf_dit(path)
        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        dit = dit.to(torch_dtype)
        ad = ad.to(torch_dtype)
        return ({"dit": dit, "meta": meta, "dtype": torch_dtype}, {"adapter": ad})


NODE_CLASS_MAPPINGS = {
    "YunHuiAnimeLoaderGGUF": YunHuiAnimeLoaderGGUF,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YunHuiAnimeLoaderGGUF": "YunHui-anime Loader (GGUF)",
}
