"""ComfyUI custom node pack for YunHui-anime.

Install: copy/symlink this directory to ComfyUI/custom_nodes/ComfyUI-YunHui-anime
and restart ComfyUI.  Provides:

  * YunHuiAnimeLoader        MODEL       (single-file DiT safetensors + adapter)
  * YunHuiAnimeSparkEncode   CONDITIONING (Spark-X2.6 text encoder, safetensors|gguf)
  * YunHuiAnimeFlowSampler   LATENT      (flow-matching Euler; T2I and I2I via strength)

Design notes (docs/PLAN.md §8): upstream ComfyUI does not know this architecture;
the pack is self-contained and does not patch ComfyUI core.  Sampling uses the same
code as training (yunhui_anime.train.flow_loss) to keep parity.

The heavy lifting (model classes) lives in `nodes_impl.py` so __init__ stays a thin
NODE_CLASS_MAPPINGS shell that can be loaded without torch when ComfyUI scans it.
"""
from __future__ import annotations

NODE_CLASS_MAPPINGS: dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}

try:
    from .nodes_impl import (  # noqa: F401
        YunHuiAnimeLoader,
        YunHuiAnimeSparkEncode,
        YunHuiAnimeFlowSampler,
    )
    NODE_CLASS_MAPPINGS = {
        "YunHuiAnimeLoader": YunHuiAnimeLoader,
        "YunHuiAnimeSparkEncode": YunHuiAnimeSparkEncode,
        "YunHuiAnimeFlowSampler": YunHuiAnimeFlowSampler,
    }
    NODE_DISPLAY_NAME_MAPPINGS = {
        "YunHuiAnimeLoader": "YunHui-anime Loader (DiT)",
        "YunHuiAnimeSparkEncode": "YunHui-anime Spark Text Encode",
        "YunHuiAnimeFlowSampler": "YunHui-anime Flow Sampler",
    }
except Exception as _e:  # pragma: no cover - ComfyUI import guard
    print(f"[ComfyUI-YunHui-anime] node import failed: {type(_e).__name__}: {_e}")

# GGUF loader (works standalone; integrates with city96 ComfyUI-GGUF when present)
try:
    from .nodes_gguf import YunHuiAnimeLoaderGGUF  # noqa: F401
    NODE_CLASS_MAPPINGS["YunHuiAnimeLoaderGGUF"] = YunHuiAnimeLoaderGGUF
    NODE_DISPLAY_NAME_MAPPINGS["YunHuiAnimeLoaderGGUF"] = "YunHui-anime Loader (GGUF)"
except Exception as _e:  # pragma: no cover
    print(f"[ComfyUI-YunHui-anime] GGUF node import failed: {type(_e).__name__}: {_e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
