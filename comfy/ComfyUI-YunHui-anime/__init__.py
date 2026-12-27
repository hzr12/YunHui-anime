"""ComfyUI custom node pack for YunHui-anime.

Install: copy/symlink this directory to ComfyUI/custom_nodes/ComfyUI-YunHui-anime
and restart ComfyUI.  Provides:

  * YunHuiAnimeLoader        MODEL, CLIP  (safetensors or GGUF; official ComfyUI KSampler/CLIPTextEncode/VAEDecode)

Design notes: the loader wraps YunHuiDiT in a comfy.model_base.BaseModel with the
exact training flow schedule (shift=3.0, v = eps - z0), exposing standard MODEL
and CLIP outputs so the official KSampler + CLIPTextEncode + VAEDecode chain works.
"""
from __future__ import annotations

NODE_CLASS_MAPPINGS: dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}

# Native ComfyUI integration: ONLY a loader node producing official MODEL + CLIP.
# Everything else (CLIPTextEncode, KSampler, schedulers, VAEDecode, SaveImage) is
# handled by official ComfyUI nodes.
try:
    from .nodes_native import YunHuiAnimeLoader  # noqa: F401
    NODE_CLASS_MAPPINGS = {"YunHuiAnimeLoader": YunHuiAnimeLoader}
    NODE_DISPLAY_NAME_MAPPINGS = {"YunHuiAnimeLoader": "YunHui-anime Loader (MODEL/CLIP)"}
except Exception as _e:  # pragma: no cover - ComfyUI import guard
    print(f"[ComfyUI-YunHui-anime] loader import failed: {type(_e).__name__}: {_e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
