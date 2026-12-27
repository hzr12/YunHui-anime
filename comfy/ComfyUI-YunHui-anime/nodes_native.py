"""ComfyUI-native loader nodes for YunHui-anime.

Only model loading / conditioning nodes live here: sampling, CFG, schedulers,
VAE decode, saving, etc. are all handled by official ComfyUI nodes
(KSampler, VAEDecode, SaveImage, ...).

Wiring in ComfyUI:
  YunHuiAnimeLoader (MODEL, CLIP) -> CLIPTextEncode (CONDITIONING)
  + EmptyLatentImage (or any official latent source) -> KSampler (LATENT)
  -> VAEDecode (official Qwen-Image VAE) -> SaveImage.

`MODEL` is a `comfy.model_base.BaseModel` subclass with the exact sigma/t timestep
mapping used during training (t' = shift*t/(1+(shift-1)*t), x_t = (1-t)z0 + t*eps),
so official KSampler / schedulers / CFG work without a custom sampler node.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

def _find_pkg_src() -> Path | None:
    """Locate `yunhui_anime` when installed inside ComfyUI/custom_nodes."""
    here = Path(__file__).resolve()
    cands = [
        here.parents[2] / "src",                                  # repo checkout: comfy/ComfyUI-YunHui-anime -> root/src
        here.parent / "src",                                       # vendored inside custom node pack
        here.parents[1] / "src",
        Path(os.environ.get("YUNHUI_SRC", "")) if os.environ.get("YUNHUI_SRC") else None,
    ]
    for c in cands:
        if c is not None and (c / "yunhui_anime").exists():
            return c
    return None

_pkg_src = _find_pkg_src()
if _pkg_src is not None and str(_pkg_src) not in sys.path:
    sys.path.insert(0, str(_pkg_src))

import comfy.model_base as cmb
import comfy.model_management as mm
import comfy.model_patcher as cmp
import comfy.model_sampling as cms
import comfy.sd as csd
from yunhui_anime.models.dit import YunHuiDiT, DiTConfig
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig


# ---------------------------------------------------------------- ComfyUI adapters
class _YunHuiLatentFormat:
    """16-channel Qwen-Image latent, 8x spatial downscale."""
    latent_channels = 16
    spacial_downscale_ratio = 8
    scale_factor = 1.0
    latent_dimensions = 2
    latent_rgb_factors = None
    latent_rgb_factors_bias = None
    taesd_decoder_name = None

    @staticmethod
    def process_in(latent):
        return latent

    @staticmethod
    def process_out(latent):
        return latent


class _YHModelSampling(torch.nn.Module, cms.CONST):
    """Instance-based model_sampling compatible with ComfyUI's BaseModel/K sampler."""
    def __init__(self, shift=3.0):
        super().__init__()
        self.shift = float(shift)
        self.multiplier = 1.0
        # sigmas tensor is used by some nodes for sigma_min/sigma_max
        u = torch.linspace(0.0, 1.0, 1001)
        self.register_buffer("sigmas", u.clone())

    @property
    def sigma_min(self):
        return 0.0

    @property
    def sigma_max(self):
        return 1.0

    def timestep(self, sigma):
        return sigma

    def sigma(self, timestep):
        return timestep

    def percent_to_sigma(self, percent):
        """Map ComfyUI denoise percent to our flow sigma t (same as training's shift)."""
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        u = 1.0 - percent
        s = self.shift
        return (s * u) / (1.0 + (s - 1.0) * u)

    # CONST mixin methods (calculate_input/denoised/noise_scaling/inverse_noise_scaling)


class YunHuiBaseModel(cmb.BaseModel):
    """BaseModel wrapper so official KSampler calls our DiT with matching t/context."""
    _shift = 3.0

    @classmethod
    def create(cls, dit, shift=3.0, dtype=torch.bfloat16, device=None):
        cfg = type("YHConfig", (), {})()
        cfg.unet_config = {"disable_unet_model_creation": True, "dtype": dtype}
        cfg.latent_format = _YunHuiLatentFormat()
        cfg.model_config = None
        cfg.manual_cast_dtype = None
        cfg.custom_operations = None
        cfg.optimizations = {"fp8": False}
        cfg.sampling_settings = {"shift": float(shift), "multiplier": 1.0}
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m.latent_format = cfg.latent_format
        m.model_config = cfg
        m.manual_cast_dtype = None
        m.device = device
        m.current_patcher = None
        m.diffusion_model = dit  # YunHuiDiT: forward(x, t, context, context_mask)
        m.diffusion_model.requires_grad_(False)
        m.diffusion_model.eval()
        m.model_type = cmb.ModelType.FLOW
        m.model_sampling = _YHModelSampling(shift=shift)
        m.adm_channels = 0
        m.concat_keys = ()
        m.memory_usage_factor = 1.0
        m.memory_usage_factor_conds = ()
        m.memory_usage_shape_process = {}
        return m

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        # Official KSampler passes sigma=t in our 0..1 flow schedule; our DiT takes
        # the same t directly (no scaling).  c_crossattn comes from CLIPTextEncode
        # via extra_conds, carrying our adapter context + optional context_mask.
        ctx = c_crossattn
        mask = kwargs.get("context_mask", None)
        if hasattr(ctx, "x"):  # comfy.sd.CONDA wrapper from extra_conds
            ctx = ctx.x
        if isinstance(ctx, dict):
            mask = ctx.get("context_mask", mask)
            ctx = ctx.get("context", ctx)
        return self.diffusion_model(x, t.to(x.dtype), ctx.to(x.dtype), mask)  # raw velocity v = eps - z0

    def extra_conds(self, **kwargs):
        # Pull our conditioning dict out of `cross_attn` produced by YunHuiCLIP.
        out = {}
        ca = kwargs.get("cross_attn", None)
        if isinstance(ca, dict):
            out["c_crossattn"] = csd.CONDCrossAttn(ca["context"])
            if ca.get("context_mask") is not None:
                out["context_mask"] = csd.CONDRegular(ca["context_mask"])
        elif ca is not None:
            out["c_crossattn"] = csd.CONDCrossAttn(ca)
        return out


class _YunHuiTextEncoder:
    """cond_stage_model for official CLIPTextEncode -> CLIP.encode_from_tokens_scheduled."""
    dtypes = [torch.bfloat16, torch.float32]

    def __init__(self, spark, adapter, max_length=64, dtype=torch.bfloat16, device=None):
        self.spark = spark
        self.adapter = adapter
        self.max_length = int(max_length)
        self.dtype = dtype
        self.device = device

    def reset_clip_options(self):
        pass

    def set_clip_options(self, opts):
        pass

    def encode_token_weights(self, tokens):
        # Official CLIPTextEncode tokenizes via our tokenizer into lists of token ids.
        # `tokens` is [[(ids, weight, start, end), ...]] for weighted prompts;
        # flatten the first prompt's token ids to a 1xL LongTensor.
        ids = []
        for entry in tokens[0]:
            seq = entry[0]
            if isinstance(seq, (list, tuple)):
                ids.extend([int(x) for x in seq])
            else:
                ids.append(int(seq))
        ids = (ids[:self.max_length] + [0] * max(0, self.max_length - len(ids)))
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        valid = torch.tensor([[1 if i < min(len(ids), self.max_length) else 0 for i in range(self.max_length)]],
                             dtype=torch.long, device=self.device)
        with torch.no_grad():
            hidden, mask = self.spark.encode_ids(input_ids, valid)
            ctx = self.adapter(hidden, mask.bool())
        return ctx.to(self.dtype), None


class _YunHuiTokenizer:
    """Minimal tokenizer interface for comfy.sd.CLIP: prompt -> [(ids, 1.0, 0, 0)]."""
    def __init__(self, spark_tokenizer, max_length=64):
        self.tok = spark_tokenizer
        self.max_length = int(max_length)

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        # Use the Spark tokenizer's own encode (HuggingFace-style) when available.
        if hasattr(self.tok, "encode"):
            ids = self.tok.encode(text or "", add_special_tokens=False)[:self.max_length]
        elif hasattr(self.tok, "__call__"):
            enc = self.tok(text or "", add_special_tokens=False)
            ids = enc.get("input_ids", [])[:self.max_length]
        else:
            ids = [(ord(c) % 32000) for c in (text or "")][:self.max_length]
        return [[(ids, 1.0)]]


# --------------------------------------------------------------- loader nodes
def _resolve_model_path(name: str, model_type: str) -> Path:
    base = Path(os.environ.get("COMFYUI_MODELS", Path(os.getcwd()) / "models"))
    candidates = [base / model_type / name, base / "unet" / name, base / name]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"model not found: {candidates}")


def _load_state(path: Path):
    from safetensors.torch import load_file
    return load_file(str(path))


class YunHuiAnimeLoader:
    """Official ComfyUI MODEL + CLIP loader for YunHui-anime (safetensors or GGUF)."""

    @classmethod
    def INPUT_TYPES(cls):
        base = Path(os.environ.get("COMFYUI_MODELS", Path(os.getcwd()) / "models"))
        yh_names = []
        for d in ("diffusion_models", "unet", ""):
            p = base / d
            if p.exists():
                yh_names += [f.name for f in p.iterdir() if f.suffix in (".safetensors", ".gguf")
                             and not f.name.startswith("Spark-")]
        if not yh_names:
            yh_names = ["YunHui-anime-v0.1-Q4_K_M.gguf", "YunHui-anime-v0.1.safetensors"]
        spark_dirs = []
        if os.environ.get("YUNHUI_ASSETS"):
            spark_dirs.append(Path(os.environ["YUNHUI_ASSETS"]))
        spark_dirs += [base / "text_encoders", base / "clip", base / "spark"]
        spark_names = []
        for d in spark_dirs:
            if d.exists():
                spark_names += [str(f) for f in sorted(d.rglob("Spark-X2.6-1.7B*.gguf"))]
        spark_backend = ["hf_safetensors"]
        if spark_names:
            spark_backend.insert(0, "gguf")
        return {"required": {
            "model_name": (yh_names, {"tooltip": "YunHui-anime .gguf or .safetensors in ComfyUI/models/diffusion_models/"}),
            "shift": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 10.0, "step": 0.1}),
            "spark_backend": (spark_backend, {"tooltip": "gguf = XHToken/Spark-X2.6-1.7B-GGUF (Q4_K_M/Q8_0); hf_safetensors = original HF snapshot"}),
        }}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "load"
    CATEGORY = "YunHui-anime"

    def load(self, model_name, shift, spark_backend="hf_safetensors"):
        """GGUF weights are dequantized to bfloat16 at runtime (matches training)."""
        from yunhui_anime.text.spark_hf import SparkHFBackend
        path = _resolve_model_path(model_name, "diffusion_models")
        dtype_t = torch.bfloat16
        meta = {}
        if path.suffix == ".gguf":
            from yunhui_anime.export.gguf_reader import read_gguf
            meta, sd = read_gguf(path)
        else:
            sd = _load_state(path)
            try:
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            except Exception:
                pass

        def g(k, d):
            return meta.get(k, d)
        dit_cfg = DiTConfig(
            depth=int(g("yunhui.dit.depth", 30)),
            hidden_size=int(g("yunhui.dit.hidden_size", 1536)),
            num_heads=int(g("yunhui.dit.num_heads", 24)),
            mlp_hidden=int(g("yunhui.dit.mlp_hidden", 6144)),
            context_dim=int(g("yunhui.dit.context_dim", 1536)),
            adaln_hidden=int(g("yunhui.dit.adaln_hidden", 256)),
            patch_size=int(g("yunhui.dit.patch_size", 2)),
            in_channels=int(g("yunhui.dit.in_channels", 16)),
        )
        ad_cfg = TextAdapterConfig(
            input_dim=int(g("yunhui.adapter.input_dim", 2048)),
            hidden_dim=int(g("yunhui.adapter.hidden_dim", 2048)),
            layers=int(g("yunhui.adapter.layers", 2)),
            num_heads=int(g("yunhui.adapter.num_heads", 8)),
            mlp_hidden=int(g("yunhui.adapter.mlp_hidden", 4096)),
            out_dim=int(g("yunhui.adapter.out_dim", 1536)),
        )
        dit = YunHuiDiT(dit_cfg).to(dtype_t)
        ad = SparkTextAdapter(ad_cfg).to(dtype_t)
        dit_sd = {k[4:]: v.to(dtype_t) for k, v in sd.items() if k.startswith("dit.")}
        ad_sd = {k[8:]: v.to(dtype_t) for k, v in sd.items() if k.startswith("adapter.")}
        dit.load_state_dict(dit_sd, strict=False)
        ad.load_state_dict(ad_sd, strict=False)
        dit.eval(); ad.eval()

        load_device = mm.get_torch_device()
        offload_device = mm.unet_offload_device()
        base_model = YunHuiBaseModel.create(dit, shift=shift, dtype=dtype_t, device=load_device)
        model = cmp.ModelPatcher(base_model, load_device=load_device, offload_device=offload_device)
        # In ComfyUI, a MODEL output is a ModelPatcher wrapping BaseModel.
        print(f"[YunHuiAnimeLoader] load_device={load_device} offload_device={offload_device} "
              f"dit_dtype={next(dit.parameters()).dtype} params={sum(p.numel() for p in dit.parameters())/1e9:.3f}B", flush=True)

        # Frozen Spark text encoder + our trained adapter exposed as official CLIP
        spark_assets = Path(os.environ.get("YUNHUI_ASSETS", "")) if os.environ.get("YUNHUI_ASSETS") else None
        mbase = Path(os.environ.get("COMFYUI_MODELS", Path(os.getcwd()) / "models"))
        if spark_assets is None or not spark_assets.exists():
            spark_assets = mbase / "text_encoders" / "hf_spark" if (mbase / "text_encoders" / "hf_spark" / "config.json").exists() else mbase / "spark"
        if spark_backend == "gguf":
            from yunhui_anime.text.spark_gguf import SparkGGUFBackend
            search = ([Path(os.environ["YUNHUI_ASSETS"])] if os.environ.get("YUNHUI_ASSETS") else []) + \
                     [mbase / "text_encoders", mbase / "clip", mbase / "spark"]
            gguf_cands = []
            for d in search:
                if d.exists():
                    gguf_cands = sorted(d.rglob("Spark-X2.6-1.7B*.gguf"))
                    if gguf_cands:
                        break
            if not gguf_cands:
                raise FileNotFoundError("Spark GGUF not found; put Spark-X2.6-1.7B-Q4_K_M.gguf in <ComfyUI>/models/text_encoders/ (or clip/ or spark/)")
            tok_dir = next((d for d in search if (d / "tokenizer.json").exists()), None)
            spark = SparkGGUFBackend(gguf_cands[0], device=load_device, dtype=torch.bfloat16,
                                     max_length=64, tokenizer_dir=tok_dir)
        else:
            spark = SparkHFBackend(model_id=str(spark_assets), device=load_device,
                                   dtype=torch.bfloat16, max_length=64)
        target = type("YHTarget", (), {})()
        target.params = {}
        target.tokenizer = _YunHuiTokenizer(spark.tokenizer, max_length=64)
        target.clip = lambda **kw: _YunHuiTextEncoder(spark, ad, max_length=64,
                                                     dtype=dtype_t, device=load_device)
        clip = csd.CLIP.__new__(csd.CLIP)
        clip.cond_stage_model = target.clip()
        clip.tokenizer = target.tokenizer
        clip.tokenizer_metadata = {}
        clip.patcher = cmp.ModelPatcher(clip.cond_stage_model,
                                       load_device=load_device, offload_device=offload_device,
                                       fast_disk=False)
        clip.patcher.hook_mode = None
        clip.patcher.is_clip = True
        clip.apply_hooks_to_conds = None
        clip.use_clip_schedule = False
        clip.layer_idx = None
        clip.tokenizer_options = {}
        return (model, clip)


NODE_CLASS_MAPPINGS = {"YunHuiAnimeLoader": YunHuiAnimeLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"YunHuiAnimeLoader": "YunHui-anime Loader (MODEL/CLIP)"}
