"""Test Q8_0 and Q4_K_M GGUF export/reader parity (zero non-finite, proper error bounds)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetensors.torch import save_file  # noqa: E402
from yunhui_anime.export.gguf_reader import read_gguf  # noqa: E402
from yunhui_anime.models.dit import DiTConfig, YunHuiDiT  # noqa: E402
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig  # noqa: E402


@pytest.mark.parametrize("quant,max_rel", [("q8_0", 0.02), ("q4_k_m", 0.15)])
def test_gguf_export_quant(quant, max_rel):
    torch.manual_seed(0)
    cfg = DiTConfig(hidden_size=256, depth=1, num_heads=4, mlp_hidden=512,
                    context_dim=256, adaln_hidden=256)
    dit = YunHuiDiT(cfg)
    with torch.no_grad():
        for m in (dit.final_adaln_out, dit.head):
            for p in m.parameters():
                p.normal_(0, 0.02)
    ad = SparkTextAdapter(TextAdapterConfig(input_dim=256, hidden_dim=256, layers=1,
                                            num_heads=4, mlp_hidden=512, out_dim=256))
    sd = {"dit." + k: v for k, v in dit.state_dict().items()}
    sd.update({"adapter." + k: v for k, v in ad.state_dict().items()})
    d = tempfile.mkdtemp()
    save_file({k: v.bfloat16() for k, v in sd.items()}, os.path.join(d, "model.safetensors"))
    json.dump({"extra": {"dit": cfg.to_dict(), "adapter": ad.config.to_dict(), "step": 1}},
              open(os.path.join(d, "meta.json"), "w", encoding="utf-8"))

    out = os.path.join(tempfile.mkdtemp(), f"m-{quant}.gguf")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "export_gguf.py"),
                        "--ckpt", d, "--out", out, "--quant", quant],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    import gguf
    reader = gguf.GGUFReader(out)
    assert len(reader.tensors) > 0
    _, rt = read_gguf(out)
    assert len(rt) == len(sd)
    for k, v in rt.items():
        assert torch.isfinite(v).all(), f"non-finite tensor {k}"
    # compare a quantized 2D weight
    ref = sd["dit.blocks.0.mlp_gate.weight"].float()
    got = rt["dit.blocks.0.mlp_gate.weight"]
    rel = float((got - ref).norm() / ref.norm())
    assert rel < max_rel, f"{quant} rel_err {rel:.4f} >= {max_rel}"
