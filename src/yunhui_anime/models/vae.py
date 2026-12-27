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

    Encoding runs in float32 with our own weighted tile blending: diffusers'
    bf16 `tiled_encode` produces NaN latents on ROCm (observed on W7900D), while
    full-frame 1024px encode OOMs in MIOpen conv3d.  fp32 tiles keep peak memory
    low (~0.3 GiB) and are numerically stable.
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
        # Load encoder weights in fp32 for stable conv3d on ROCm (only ~1GB total).
        vae = AutoencoderKLQwenImage.from_pretrained(path, torch_dtype=torch.float32, **kwargs)
        if hasattr(vae, "enable_tiling"):
            # Disable diffusers' own tiled_encode; we implement stable fp32 tiling below.
            vae.use_tiling = False
        wrapper = cls(vae, dtype=dtype, device=device)
        wrapper.tile_size = int(tile_size)
        wrapper.tile_stride = int(tile_stride)
        print(f"[vae] fp32 weighted-tile encode: tile={tile_size}, stride={tile_stride}", flush=True)
        return wrapper

    @torch.no_grad()
    def _encode_full(self, x5: torch.Tensor) -> torch.Tensor:
        """Encode a 5D [B,3,1,H,W] fp32 tile -> raw latent [B,32,1,h/8,w/8]."""
        if hasattr(self.model, "_encode"):
            enc = self.model._encode(x5)
        else:
            enc = self.model.encode(x5, return_dict=False)[0]
        if hasattr(enc, "latent_dist"):
            enc = enc.latent_dist
        if isinstance(enc, (tuple, list)):
            enc = enc[0]
        # Use the deterministic posterior MEAN (== DiagonalGaussianDistribution.mode),
        # NOT .latents which is mean + std * randn (random sample).  Random sampling
        # inflates z0 variance and blows up the flow-matching loss (~24 vs ~2).
        if isinstance(enc, torch.Tensor):
            # Raw encoder output [B, 32, 1, h, w]: first 16 = mean, last 16 = logvar.
            return enc[:, :16]
        if hasattr(enc, "mean") and hasattr(enc, "std"):
            return enc.mean
        if hasattr(enc, "latents"):
            return enc.latents
        m = enc.mode()
        return m[0] if isinstance(m, tuple) else m

    @staticmethod
    def _blend_weight(h: int, w: int, overlap: int, device, dtype) -> torch.Tensor:
        """Smooth 2D accumulation weight: 1 in tile interior, linear ramp in overlap."""
        def axis(n: int) -> torch.Tensor:
            if n <= overlap:
                return torch.ones(n, device=device, dtype=dtype)
            ramp = torch.linspace(0.5, 1.0, overlap + 1, device=device, dtype=dtype)[:-1]
            return torch.cat([ramp, torch.ones(n - overlap, device=device, dtype=dtype)])
        wy, wx = axis(h), axis(w)
        return wy[:, None] * wx[None, :]

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B,3,H,W] in [-1,1] -> normalized latents [B,16,H/8,W/8]."""
        x = images.float()  # fp32 throughout VAE encoder (bf16 conv3d NaNs on ROCm)
        b, _, h, w = x.shape
        ps = 8  # spatial compression ratio
        tile = getattr(self, "tile_size", 256)
        stride = tile - ps  # 8-pixel latent overlap guarantees full coverage with exact edge tiles
        # Edge-aligned tile grid: intermediate tiles step by `stride`, final tile
        # lands exactly on the image edge (every tile is `tile` x `tile` pixels).
        import os as _os
        use_tiling = _os.environ.get("VAE_TILING", "1") == "1" and (h > tile or w > tile)
        if use_tiling:
            tops = sorted(set(list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]))
            lefts = sorted(set(list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]))
        overlap = 8  # latent-space overlap for smooth blending

        if not use_tiling:
            z = self._encode_full(x.unsqueeze(2))[:, :, 0]  # keep mean (16ch)
        else:
            lh, lw = h // ps, w // ps
            th_lat, tw_lat = tile // ps, tile // ps
            acc = None
            wsum = None
            for top in tops:
                for left in lefts:
                    y0, x0 = top // ps, left // ps
                    y1, x1 = min(lh, y0 + th_lat), min(lw, x0 + tw_lat)
                    patch = torch.nn.functional.pad(
                        x[:, :, top:top + tile, left:left + tile],
                        (0, max(0, tile - (w - left)), 0, max(0, tile - (h - top))),
                        mode="replicate")
                    if hasattr(self.model, "clear_cache"):
                        self.model.clear_cache()
                    zt = self._encode_full(patch.unsqueeze(2))[:, :, 0]  # [B,16,th_lat,tw_lat]
                    if acc is None:
                        acc = torch.zeros((b, zt.shape[1], lh, lw), device=x.device, dtype=torch.float32)
                        wsum = torch.zeros((lh, lw), device=x.device, dtype=torch.float32)
                    vh, vw = y1 - y0, x1 - x0
                    wt = self._blend_weight(vh, vw, overlap, x.device, torch.float32)
                    acc[:, :, y0:y1, x0:x1] += zt[:, :, :vh, :vw] * wt
                    wsum[y0:y1, x0:x1] += wt
            z = acc / wsum.clamp_min(1e-6)

        mean = self.latents_mean.to(z.device, z.dtype)
        std = self.latents_std.to(z.device, z.dtype)
        return (z - mean) / std

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """normalized latents [B,16,H/8,W/8] -> images [B,3,H,W] in [-1,1]."""
        z = latents.float()
        mean = self.latents_mean.to(z.device, z.dtype)
        std = self.latents_std.to(z.device, z.dtype)
        z = z * std + mean
        z5 = z.unsqueeze(2)
        out = self.model.decode(z5, return_dict=False)[0]
        return out[:, :, 0]
