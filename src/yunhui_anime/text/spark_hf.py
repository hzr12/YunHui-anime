"""Frozen Spark-X2.6-1.7B text encoder backend (safetensors via transformers).

Only used for *feature extraction*: returns the final-layer RMSNorm hidden states
[L, 2048] per prompt.  The backbone is never trained (parameters are frozen).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

DEFAULT_MODEL_ID = "XHToken/Spark-X2.6-1.7B"
# Official revision we inspected (2026-12-25); pin for reproducibility.
DEFAULT_REVISION = "68502687140ab16c523253f667bc9c74265da7e0"


def patch_transformers5_tied_keys() -> bool:
    """Make transformers 5.x tolerate 4.x-style list `_tied_weights_keys`.

    Official modeling_spark.py declares `_tied_weights_keys = ["lm_head.weight"]` (a
    list), while transformers 5.x `PreTrainedModel.get_expanded_tied_weights_keys()`
    expects a dict and crashes on `tied_mapping.keys()` during `post_init()`.

    Patching the *base class method* works regardless of when trust_remote_code
    dynamically imports modeling_spark.py (AutoConfig only loads configuration_spark.py,
    so patching the Spark class eagerly before from_pretrained cannot work).

    Returns True on first application (transformers 5.x), False otherwise.
    """
    try:
        from transformers.modeling_utils import PreTrainedModel
    except ImportError:
        return False
    orig = getattr(PreTrainedModel, "get_expanded_tied_weights_keys", None)
    if orig is None:
        return False  # transformers 4.x has no such method and needs no shim
    if getattr(PreTrainedModel, "_yh_tied_keys_shim", False):
        return False

    def _safe_get_expanded_tied_weights_keys(self, *args, **kwargs):
        tm = getattr(self, "_tied_weights_keys", None)
        if isinstance(tm, (list, tuple)):
            # Convert 4.x list of tied weight names to a 5.x target->source dict.
            # Spark's config has tie_word_embeddings=False, so this is a no-op in practice.
            self._tied_weights_keys = {k: "model.embedding.weight" for k in tm}
        return orig(self, *args, **kwargs)

    PreTrainedModel.get_expanded_tied_weights_keys = _safe_get_expanded_tied_weights_keys
    PreTrainedModel._yh_tied_keys_shim = True
    return True


def patch_spark_for_transformers5(module) -> bool:
    """Make the official modeling_spark.py work on transformers 5.x.

    The official modeling_spark.py calls
        create_causal_mask(**mask_kwargs)  with kw 'input_embeds' and 'cache_position'
    but transformers 5.x renamed the argument to 'inputs_embeds' and dropped
    'cache_position'.  Wrapping the two mask functions (renaming / dropping the
    kwargs) makes the *unchanged* official Spark code run on 5.x. We verified
    this on transformers 5.22.2 with a tiny Spark2_5Model forward (CPU).

    Additionally converts `_tied_weights_keys` list -> dict on any Spark class
    already present in `module` (see also patch_transformers5_tied_keys).

    Returns True when the shim was applicable (i.e. 5.x semantics detected).
    """
    import inspect
    for cls in vars(module).values():
        if isinstance(cls, type) and isinstance(getattr(cls, "_tied_weights_keys", None), (list, tuple)):
            cls._tied_weights_keys = {k: "model.embedding.weight" for k in cls._tied_weights_keys}

    c = getattr(module, "create_causal_mask", None)
    s = getattr(module, "create_sliding_window_causal_mask", None)
    if c is None or s is None:
        return False
    params = set(inspect.signature(c).parameters)
    if "input_embeds" in params:
        return False  # transformers 4.x: no shim needed

    def _wrap(fn):
        def w(*a, **k):
            if "input_embeds" in k:
                k["inputs_embeds"] = k.pop("input_embeds")
            if "cache_position" in k:
                k.pop("cache_position")
            return fn(*a, **k)
        return w

    module.create_causal_mask = _wrap(c)
    module.create_sliding_window_causal_mask = _wrap(s)
    return True


class SparkHFBackend(nn.Module):
    def __init__(self, model_id: str | Path = DEFAULT_MODEL_ID, revision: str | None = DEFAULT_REVISION,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cpu",
                 tokenizer_id: str | None = None, max_length: int = 128):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForCausalLM
        local_path = Path(model_id).expanduser()
        if local_path.is_dir():
            # A local snapshot contains config/code/tokenizer/weights together.
            # Never ask the Hub for a pinned revision when the caller gave us a local dir.
            model_id = str(local_path.resolve())
            revision = None
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id or model_id, revision=revision, trust_remote_code=True,
            use_fast=True, local_files_only=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 1) Base-class shim must be installed BEFORE from_pretrained() calls post_init().
        self.tied_keys_shim = patch_transformers5_tied_keys()

        # 2) Load the model (trust_remote_code dynamically imports modeling_spark.py here).
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, trust_remote_code=True,
            torch_dtype=dtype, device_map=None, low_cpu_mem_usage=True,
        )

        # 3) Now that modeling_spark.py is in sys.modules, apply the mask shim before
        #    any forward pass (encode_ids -> create_causal_mask).
        import sys as _sys
        self.used_tf5_shim = False
        for mod_name, mod in list(_sys.modules.items()):
            if "modeling_spark" in mod_name and hasattr(mod, "create_causal_mask"):
                self.used_tf5_shim = patch_spark_for_transformers5(mod) or self.used_tf5_shim
        if self.tied_keys_shim or self.used_tf5_shim:
            print(f"[spark-hf] transformers 5.x shim active "
                  f"(tied_keys={self.tied_keys_shim}, mask={self.used_tf5_shim})", flush=True)

        self.model.to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                   layer: int | None = None) -> torch.Tensor:
        """Return hidden states for the provided token ids. [B,L,H]."""
        out = self.model.model(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=False, return_dict=True)
        return out.last_hidden_state

    @torch.no_grad()
    def encode_texts(self, texts: list[str], max_length: int | None = None,
                     device: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize + encode. Returns (hidden [B,L,H], mask [B,L] bool)."""
        ml = max_length or self.max_length
        tok = self.tokenizer(texts, padding=True, truncation=True, max_length=ml,
                             return_tensors="pt")
        device = device or next(self.model.parameters()).device
        ids = tok["input_ids"].to(device)
        mask = tok["attention_mask"].to(device)
        hidden = self.encode_ids(ids, mask)
        return hidden, mask.bool()
