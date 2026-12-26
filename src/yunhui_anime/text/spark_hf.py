"""Frozen Spark-X2.6-1.7B text encoder backend (safetensors via transformers).

Only used for *feature extraction*: returns the final-layer RMSNorm hidden states
[L, 2048] per prompt.  The backbone is never trained (parameters are frozen).
"""
from __future__ import annotations

import torch
from torch import nn

DEFAULT_MODEL_ID = "XHToken/Spark-X2.6-1.7B"
# Official revision we inspected (2026-12-25); pin for reproducibility.
DEFAULT_REVISION = "68502687140ab16c523253f667bc9c74265da7e0"


def patch_spark_for_transformers5(module) -> bool:
    """Make the official modeling_spark.py work on transformers 5.x.

    The official modeling_spark.py calls
        create_causal_mask(**mask_kwargs)  with kw 'input_embeds' and 'cache_position'
    but transformers 5.x renamed the argument to 'inputs_embeds' and dropped
    'cache_position'.  Wrapping the two mask functions (renaming / dropping the
    kwargs) makes the *unchanged* official Spark code run on 5.x. We verified
    this on transformers 5.22.2 with a tiny Spark2_5Model forward (CPU).

    Additionally, transformers 5.x `get_expanded_tied_weights_keys` expects
    `_tied_weights_keys` to be a dict mapping target->source, while the official
    Spark class declares `_tied_weights_keys = ["lm_head.weight"]` (list, 4.x
    style).  Convert it to {"lm_head.weight": "model.embedding.weight"}
    (only when tie_word_embeddings=True would it matter; Spark's config has
    tie_word_embeddings=False, but post_init still calls the function).

    Returns True when the shim was applicable (i.e. 5.x semantics detected).
    """
    import inspect
    # 1) _tied_weights_keys list -> dict (patch class before instantiation)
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
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, revision: str | None = DEFAULT_REVISION,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cpu",
                 tokenizer_id: str | None = None, max_length: int = 128):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id or model_id, revision=revision, trust_remote_code=True,
            use_fast=True, local_files_only=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Apply the transformers 5.x shim BEFORE from_pretrained instantiates the class:
        # _tied_weights_keys list->dict patch must happen in module dict before post_init.
        from transformers import AutoConfig
        import sys as _sys
        cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        self.used_tf5_shim = False
        for mod_name, mod in list(_sys.modules.items()):
            if "modeling_spark" in mod_name and hasattr(mod, "create_causal_mask"):
                self.used_tf5_shim = patch_spark_for_transformers5(mod) or self.used_tf5_shim
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, trust_remote_code=True,
            torch_dtype=dtype, device_map=None, low_cpu_mem_usage=True,
        )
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
