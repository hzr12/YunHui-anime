"""Verify the transformers-5 compatibility shim for official modeling_spark.py.

This test runs in a venv that has transformers 5.x installed (e.g. .venv_tf522).
It loads the *unmodified* official Spark model code copied into reference_downloads/spark_pkg,
applies yunhui_anime.text.spark_hf.patch_spark_for_transformers5, then compares a tiny
Spark forward against the reference output produced under transformers 4.57.1.

Skip when the env doesn't have the official code or the reference fixture.
"""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPARK_PKG = ROOT / "reference_downloads" / "spark_pkg"
STATE = ROOT / "tests" / "spark_tiny_state.pt"
CFG = ROOT / "tests" / "spark_tiny_cfg.pt"
REF = ROOT / "tests" / "spark_tiny_out457.pt"

def _has_transformers() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not (SPARK_PKG.exists() and STATE.exists() and CFG.exists() and REF.exists() and _has_transformers()),
    reason="Spark 5.x shim fixtures / transformers not present",
)


def _tiny():
    import importlib
    import transformers
    sys.path.insert(0, str(ROOT / "reference_downloads"))
    ms = importlib.import_module("spark_pkg.modeling_spark")
    from yunhui_anime.text.spark_hf import patch_spark_for_transformers5
    applied = patch_spark_for_transformers5(ms)
    cfgd = torch.load(CFG, weights_only=False)
    cfg = ms.Spark2_5Config(**{k: v for k, v in cfgd["config"].items() if k not in ("model_type",)})
    m = ms.Spark2_5Model(cfg)
    m.load_state_dict(torch.load(STATE, weights_only=True))
    m.eval()
    return m, cfgd["ids"], applied, transformers.__version__


def test_spark_forward_matches_transformers_4_57_reference():
    m, ids, applied, tfver = _tiny()
    with torch.no_grad():
        out = m(input_ids=ids).last_hidden_state
    ref = torch.load(REF, weights_only=True)
    assert out.shape == ref.shape
    diff = (out - ref).abs()
    print(f"\n[shim] transformers {tfver} applied={applied} maxdiff={float(diff.max()):.3e} "
          f"rel={float(diff.norm()/ref.norm()):.3e}")
    assert float(diff.max()) < 1e-4
    assert float(diff.norm() / ref.norm()) < 1e-4


def test_shim_noop_on_transformers_4():
    """If transformers 4.x is installed the shim should be a no-op (returns False)."""
    try:
        import transformers
    except Exception:
        pytest.skip("no transformers")
    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        pytest.skip("only meaningful on transformers 4.x")
    import importlib
    ms = importlib.import_module("spark_pkg.modeling_spark")
    from yunhui_anime.text.spark_hf import patch_spark_for_transformers5
    assert patch_spark_for_transformers5(ms) is False


def test_shim_fixes_tied_weights_keys_type():
    """transformers 5.x post_init calls get_expanded_tied_weights_keys which expects a dict."""
    import importlib
    ms = importlib.import_module("spark_pkg.modeling_spark")
    from yunhui_anime.text.spark_hf import patch_spark_for_transformers5
    patch_spark_for_transformers5(ms)
    tk = ms.Spark2_5ForCausalLM._tied_weights_keys
    assert isinstance(tk, dict), f"expected dict, got {type(tk)}"
    assert "lm_head.weight" in tk
    cfgd = torch.load(CFG, weights_only=False)
    cfg = ms.Spark2_5Config(**{k: v for k, v in cfgd["config"].items() if k not in ("model_type",)})
    cfg.tie_word_embeddings = True  # force the get_expanded_tied_weights_keys path
    m = ms.Spark2_5ForCausalLM(cfg)
    assert m(input_ids=cfgd["ids"]).logits.shape[0] == cfgd["ids"].shape[0]


def test_tied_keys_shim_survives_late_dynamic_import():
    """Cloud failure order: base shim installed before trust_remote_code loads modeling_spark."""
    from yunhui_anime.text.spark_hf import patch_transformers5_tied_keys
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        assert patch_transformers5_tied_keys() is False
        pytest.skip("transformers 4.x needs no tied-keys shim")
    assert patch_transformers5_tied_keys() is True  # second call is idempotent (returns False)
    assert patch_transformers5_tied_keys() is False
    import importlib
    ms = importlib.import_module("spark_pkg.modeling_spark")
    cfgd = torch.load(CFG, weights_only=False)
    cfg = ms.Spark2_5Config(**{k: v for k, v in cfgd["config"].items() if k not in ("model_type",)})
    m = ms.Spark2_5ForCausalLM(cfg)  # previously crashed with AttributeError: 'list' object has no attribute 'keys'
    assert m(input_ids=cfgd["ids"]).logits.shape[0] == cfgd["ids"].shape[0]


def test_spark_hf_backend_loads_local_snapshot(tmp_path):
    """The real SparkHFBackend/AutoModel path must work from a local assets/spark dir."""
    import json
    import shutil
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    d = tmp_path / "spark"
    d.mkdir()
    for f in ("modeling_spark.py", "configuration_spark.py"):
        shutil.copy(SPARK_PKG / f, d / f)
    cfgd = torch.load(CFG, weights_only=False)
    cfg = dict(cfgd["config"])
    cfg.update(
        architectures=["Spark2_5ForCausalLM"],
        auto_map={
            "AutoConfig": "configuration_spark.Spark2_5Config",
            "AutoModel": "modeling_spark.Spark2_5Model",
            "AutoModelForCausalLM": "modeling_spark.Spark2_5ForCausalLM",
        },
        tie_word_embeddings=True,  # same as the real Spark config.json
    )
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sd = torch.load(STATE, weights_only=True)
    # The real HF checkpoint has no lm_head.weight either: it is tied to the embedding.
    save_file({"model." + k: v for k, v in sd.items()}, str(d / "model.safetensors"))
    tok = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                   pad_token="[PAD]", eos_token="[EOS]")
    fast.save_pretrained(str(d))

    from yunhui_anime.text.spark_hf import SparkHFBackend
    be = SparkHFBackend(model_id=str(d), dtype=torch.float32, device="cpu", max_length=12)
    assert be.model_id == str(d.resolve())
    assert be.revision is None
    assert be.model.lm_head.weight is be.model.model.embedding.weight
    with torch.no_grad():
        ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]])
        out = be.encode_ids(ids)
    assert out.shape == (1, 12, 64)
    assert not out.requires_grad
    assert all(not p.requires_grad for p in be.parameters())
    # encode_texts exercises the local tokenizer as well as the mask shim.
    hidden, mask = be.encode_texts(["hello world"], max_length=12)
    assert hidden.shape[0] == 1 and mask.shape == hidden.shape[:2]
