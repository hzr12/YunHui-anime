"""Tiny dummy blocks for CPU smoke runs (no weights, no downloads)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class DummyVAE(torch.nn.Module):
    """Deterministic stand-in for QwenImageVAE: area-pools to H/8, repeats to 16ch."""

    def encode(self, images):
        b, c, h, w = images.shape
        return F.interpolate(images.mean(dim=1, keepdim=True), size=(h // 8, w // 8),
                             mode="area").repeat(1, 16, 1, 1)

    def decode(self, z):
        b = z.shape[0]
        return F.interpolate(z[:, :3], size=(z.shape[-2] * 8, z.shape[-1] * 8), mode="nearest")


class DummySpark(torch.nn.Module):
    """Deterministic stand-in for Spark encoder: one-hot of token id % dim."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def encode_ids(self, input_ids, attention_mask=None):
        return F.one_hot(input_ids % self.dim, self.dim).float()
