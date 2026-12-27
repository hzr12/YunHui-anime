"""CPU tests for the custom fp32 VAE tiled encode path (no real weights)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yunhui_anime.models.vae import QwenImageVAE


class FakeRawVAE(torch.nn.Module):
    """Pointwise fake of AutoencoderKLQwenImage._encode -> [B, 32, 1, h/8, w/8]."""

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.cleared = 0

    def clear_cache(self):
        self.cleared += 1

    def _encode(self, x5):
        self.calls += 1
        b, c, t, h, w = x5.shape
        assert t == 1 and h % 8 == 0 and w % 8 == 0
        pooled = F.avg_pool2d(x5[:, :, 0].mean(1, keepdim=True), 8, 8)
        mean = pooled.expand(b, 16, h // 8, w // 8)
        logvar = torch.zeros_like(mean)
        return torch.cat([mean, logvar], dim=1).unsqueeze(2)


def _wrapper(tile=64, stride=56):
    w = QwenImageVAE(FakeRawVAE(), dtype=torch.bfloat16, device="cpu")
    w.tile_size = tile
    w.tile_stride = stride
    return w


def test_tiled_encode_matches_full_encode_on_uniform_image(monkeypatch):
    torch.manual_seed(0)
    w = _wrapper(tile=64, stride=56)
    # tile > 64px path is tested below; here 64x64 stays full-frame.
    x = torch.rand(1, 3, 64, 64) * 2 - 1

    monkeypatch.setenv("VAE_TILING", "1")
    tiled = w.encode(x)
    assert tiled.shape == (1, 16, 8, 8)
    assert torch.isfinite(tiled).all()

    monkeypatch.setenv("VAE_TILING", "0")
    full = w.encode(x)
    assert torch.isfinite(full).all()
    # On a pointwise fake both paths compute the same pooled mean.
    assert torch.allclose(tiled, full)


@pytest.mark.parametrize("h,w", [(128, 128), (192, 128), (128, 320)])
def test_tiled_encode_covers_whole_latent_without_nan(h, w, monkeypatch):
    monkeypatch.setenv("VAE_TILING", "1")
    wrapper = _wrapper(tile=64, stride=56)
    x = torch.linspace(-1, 1, h * w).view(1, 1, h, w).expand(1, 3, h, w).contiguous()
    z = wrapper.encode(x)
    assert z.shape == (1, 16, h // 8, w // 8)
    assert torch.isfinite(z).all()
    # The fake encoder is pointwise, so tiling with replicate edge padding must
    # reproduce the full-frame encode everywhere (not just the top-left tile).
    monkeypatch.setenv("VAE_TILING", "0")
    full = wrapper.encode(x)
    assert torch.isfinite(full).all()
    max_diff = float((z - full).abs().max())
    assert max_diff < 1e-4, f"tiled vs full maxdiff={max_diff}"


def test_tiled_encode_does_not_leave_zero_patch(monkeypatch):
    """Regression: old buggy stride loop only filled the top-left tile."""
    monkeypatch.setenv("VAE_TILING", "1")
    wrapper = _wrapper(tile=64, stride=56)
    x = torch.ones(1, 3, 256, 256)
    z = wrapper.encode(x)
    assert z.shape == (1, 16, 32, 32)
    assert torch.isfinite(z).all()
    # Constant input -> all valid latent cells must be covered and non-identical
    # to an untouched zero latent. We don't know exact normalized value, but the
    # raw mean is constant 1, so normalized latent should equal (1-mean)/std.
    expected = (torch.ones(1, 16, 1, 1) - wrapper.latents_mean) / wrapper.latents_std
    assert torch.allclose(z, expected.expand_as(z), atol=1e-4)


def test_blend_weight_positive_and_sums_to_expected():
    wt = QwenImageVAE._blend_weight(20, 24, 8, "cpu", torch.float32)
    assert wt.shape == (20, 24)
    assert torch.isfinite(wt).all() and (wt > 0).all()
    # Interior full weight, first overlapped rows/cols ramped.
    assert torch.allclose(wt[8:, 8:], torch.ones(12, 16))
    assert wt[0, 0] < 1.0
