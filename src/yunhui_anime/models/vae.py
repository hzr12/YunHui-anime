"""Qwen-Image VAE wrapper (frozen): encode images -> normalized latents, decode."""
from __future__ import annotations

import torch
from torch import nn

LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
]


class QwenImageVAE(nn.Module):
    """Wraps diffusers' AutoencoderKLQwenImage.

    The diffusers model works on 5D [B,C,T,H,W] video tensors; for images we add
    T=1 and squeeze after.  Normalization is done here using the fixed per-channel
    stats from the config (the diffusers pipeline does (z - mean)/std outside).
    """

    def __init__(self, model, dtype: torch.dtype = torch.bfloat16, device=None):
        super().__init__()
        self.model = model
        self.dtype = dtype
        if device is not None:
            self.model.to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        mean = torch.tensor(LATENTS_MEAN, dtype=torch.float32)
        std = torch.tensor(LATENTS_STD, dtype=torch.float32)
        self.register_buffer("latents_mean", mean.view(1, -1, 1, 1), persistent=False)
        self.register_buffer("latents_std", std.view(1, -1, 1, 1), persistent=False)

    @classmethod
    def from_pretrained(cls,path: str, dtype=torch.bfloat16, device="cpu",
                        tile_size: int = 256, tile_stride: int = 192, **kwargs):
        from diffusers import AutoencoderKLQwenImage
        vae = AutoencoderKLQwenImage.from_pretrained(path, torch_dtype=dtype, **kwargs)
        # Full-frame 1024px VAE encode needs >5 GiB for a single conv3d activation
        # (measured OOM on 48GB ROCm). Tiled encode splits into overlapping 256px
        # tiles with 64px blend, cutting peak VAE activation ~16x with seamless output.
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling(tile_sample_min_height=tile_size,
                              tile_sample_min_width=tile_size,
                              tile_sample_stride_height=tile_stride,
                              tile_sample_stride_width=tile_stride)
            print(f"[vae] tiling enabled: tile={tile_size}, stride={tile_stride}", flush=True)
        return cls(vae, dtype=dtype, device=device)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B,3,H,W] in [-1,1] -> normalized latents [B,16,H/8,W/8].

        diffusers 0.36 returns AutoencoderKLOutput(latent_dist=posterior);
        diffusers 0.43 returns the posterior (DiagonalGaussianDistribution) directly.
        """
        x = images.to(self.dtype)
        x5 = x.unsqueeze(2)  # [B,3,1,H,W]
        posterior = self.model.encode(x5, return_dict=False)[0]
        if hasattr(posterior, "latent_dist"):
            posterior = posterior.latent_dist
        z = posterior.mode() if hasattr(posterior, "mode") else posterior.latents
        z = z[:, :, 0]  # [B,16,H/8,W/8]
        mean = self.latents_mean.to(z.device, z.dtype)
        std = self.latents_std.to(z.device, z.dtype)
        return ((z - mean) / std)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """normalized latents [B,16,H/8,W/8] -> images [B,3,H,W] in [-1,1]."""
        z = latents.to(self.dtype)
        mean = self.latents_mean.to(z.device, z.dtype)
        std = self.latents_std.to(z.device, z.dtype)
        z = z * std + mean
        z5 = z.unsqueeze(2)
        out = self.model.decode(z5, return_dict=False)[0]
        return out[:, :, 0]
