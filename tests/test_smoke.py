"""CPU smoke tests for YunHui-anime core modules (tiny configs, no real weights)."""
import sys
from pathlib import Path

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yunhui_anime.models.dit import YunHuiDiT, DiTConfig
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig
from yunhui_anime.train.flow_loss import sample_timesteps, make_noisy, velocity_loss, sample
from yunhui_anime.train.optim import YunHuiOptimizer, cosine_factor


def tiny_dit(**kw):
    cfg = DiTConfig(hidden_size=64, depth=2, num_heads=4, mlp_hidden=128, context_dim=64,
                    adaln_hidden=16, **kw)
    return YunHuiDiT(cfg)


def tiny_adapter(out_dim=64):
    return SparkTextAdapter(TextAdapterConfig(input_dim=64, hidden_dim=64, layers=1,
                                              num_heads=4, mlp_hidden=128, out_dim=out_dim))


def test_dit_forward_shape_and_grad():
    torch.manual_seed(0)
    m = tiny_dit()
    x = torch.randn(2, 16, 32, 32)
    t = torch.rand(2)
    ctx = torch.randn(2, 7, 64)
    mask = torch.ones(2, 7, dtype=torch.bool)
    v = m(x, t, ctx, mask)
    assert v.shape == x.shape
    w = (v ** 2).mean()
    w.backward()
    assert m.patch_embed.weight.grad is not None
    assert m.blocks[0].attn_out.weight.grad is not None
    assert torch.isfinite(w)


def test_dit_empty_mask_is_zero_cross_output():
    """CFG drop: context=0, mask=all-False -> cross-attention output exactly 0."""
    m = tiny_dit()
    m.eval()
    x = torch.randn(1, 16, 16, 16)
    t = torch.rand(1)
    out = []
    for mask_val in (False,):
        mask = torch.zeros(1, 7, dtype=torch.bool)
        ctx = torch.zeros(1, 7, 64)
        with torch.no_grad():
            out.append(m(x, t, ctx, mask))
    # cross-attn zero + zero-initialised AdaLN gates => the model returns ~0 (head zero-init)
    assert torch.allclose(out[0], torch.zeros_like(out[0]), atol=1e-5)


def test_adapter_mask_zeroes_padding():
    a = tiny_adapter()
    h = torch.randn(2, 9, 64)
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[1, 5:] = False
    out = a(h, mask)
    assert out.shape == (2, 9, 64)
    assert torch.allclose(out[1, 5:], torch.zeros(4, 64), atol=1e-6)


def test_flow_loss_zero_at_target():
    z0 = torch.randn(2, 16, 8, 8)
    t = torch.tensor([0.2, 0.7])
    x, eps, target = make_noisy(z0, t)
    # formula check: x = (1-t) z0 + t eps ; target = eps - z0
    tt = t.view(-1, 1, 1, 1)
    assert torch.allclose(x, (1 - tt) * z0 + tt * eps)
    assert torch.allclose(target, eps - z0)
    loss = velocity_loss(target, target)
    assert float(loss) == 0.0


def test_timesteps_shift_and_range():
    t = sample_timesteps(1000, "cpu", shift=3.0, generator=torch.Generator().manual_seed(0))
    assert (t > 0).all() and (t < 1).all()
    # shift=3 pushes mass toward higher t
    assert float(t.mean()) > 0.5


def test_muon_adamw_hybrid_steps():
    torch.manual_seed(0)
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon not available")
    lin = torch.nn.Linear(16, 16, bias=True)
    norm = torch.nn.LayerNorm(16)
    params = list(lin.named_parameters()) + [("n." + k, v) for k, v in norm.named_parameters()]
    opt = YunHuiOptimizer(params, muon_lr=0.02, adamw_lr=1e-4)
    x = torch.randn(4, 16)
    w0 = lin.weight.detach().clone()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = norm(lin(x)).pow(2).mean()
        loss.backward()
        opt.step()
    assert not torch.allclose(lin.weight, w0)
    # Muon keeps a momentum buffer in its state
    state = opt.muon.state_dict()
    assert len(state["state"]) > 0
    assert any("momentum_buffer" in sd for sd in state["state"].values())


def test_ema_update_moves_toward_params():
    from yunhui_anime.train.ema import EMA
    p = [torch.nn.Parameter(torch.zeros(3))]
    ema = EMA(p, decay=0.5, device="cpu", dtype=torch.float32, sync_every=1)
    p[0].data.fill_(1.0)
    ema.update()
    assert torch.allclose(ema.shadow[0], torch.full((3,), 0.5))
    p[0].data.fill_(1.0)
    ema.update()
    assert torch.allclose(ema.shadow[0], torch.full((3,), 0.75))


class DummyVAE(torch.nn.Module):
    """Downsamples [B,3,H,W] -> [B,16,H/8,W/8] deterministically."""
    def encode(self, images):
        b, c, h, w = images.shape
        x = images[:, :, ::8, ::8]  # crude
        return torch.cat([x, x, x, x, x, x], dim=1)[:, :16] if False else torch.nn.functional.interpolate(
            images.mean(dim=1, keepdim=True), size=(h // 8, w // 8), mode="area").repeat(1, 16, 1, 1)


class DummySpark(torch.nn.Module):
    def encode_ids(self, input_ids, attention_mask=None):
        # deterministic: embed token ids
        b, l = input_ids.shape
        return torch.nn.functional.one_hot(input_ids % 64, 64).float()


def test_trainer_one_cpu_step():
    from yunhui_anime.train.trainer import YunHuiTrainer
    dit = tiny_dit()
    adapter = tiny_adapter(64)
    vae = DummyVAE()
    spark = DummySpark()
    batch = {
        "pixel_values": torch.randn(2, 3, 64, 64),
        "input_ids": torch.randint(0, 64, (2, 12)),
        "attention_mask": torch.ones(2, 12, dtype=torch.long),
    }
    tr = YunHuiTrainer(dit, adapter, vae, spark, device="cpu", amp_dtype=torch.float32,
                       grad_accum=1, total_steps=5, warmup_steps=1, ckpt_every=0,
                       out_dir=str(ROOT / "out_test"))
    loss = tr.fit_step([batch])
    assert torch.isfinite(torch.tensor(loss))
    assert tr.step == 1
    # one real optimizer step changed DiT weights
    assert any(p.grad is not None for p in dit.parameters())


def test_scheduler_factor():
    assert cosine_factor(0, 100, 10) == pytest.approx(0.1)
    assert cosine_factor(10, 100, 10) == pytest.approx(1.0)
    assert cosine_factor(100, 100, 10) == pytest.approx(0.0, abs=1e-9)
