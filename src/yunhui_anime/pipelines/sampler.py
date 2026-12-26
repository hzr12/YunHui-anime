"""YunHui-anime inference: T2I and I2I (SDEdit) using the same DiT + adapter.

Flow:
    texts -> Spark (frozen) -> hidden [B,L,2048] -> adapter -> ctx [B,L,1536]
    noise -> Euler integrate velocity field from t=1 -> 0 -> latent -> VAE.decode -> image
    I2I:  source image -> VAE.encode -> z0 ; x_{t0} = (1-t0) z0 + t0 noise ; integrate t0 -> 0
"""
from __future__ import annotations

import torch

from ..train.flow_loss import sample, velocity_loss  # noqa: F401


class YunHuiPipeline:
    def __init__(self, dit, adapter, vae, text_encoder=None, device="cpu",
                 amp_dtype=torch.bfloat16):
        self.dit = dit.to(device).eval()
        self.adapter = adapter.to(device).eval()
        self.vae = vae.to(device).eval()
        self.text_encoder = text_encoder
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype

    # ------------------------------------------------------------------
    def encode_text(self, texts: list[str], max_length: int = 64):
        """Return (context [B,L,1536], mask [B,L] bool)."""
        if self.text_encoder is None:
            raise RuntimeError("text_encoder is required for text2image")
        with torch.no_grad():
            tok = self.text_encoder.tokenizer(texts, padding=True, truncation=True,
                                              max_length=max_length, return_tensors="pt")
            ids = tok["input_ids"].to(self.device)
            mask = tok["attention_mask"].to(self.device)
            hidden = self.text_encoder.encode_ids(ids, mask)
            ctx = self.adapter(hidden, mask.bool())
        return ctx, mask.bool()

    @torch.no_grad()
    def __call__(self, prompt: str | list[str], height: int = 512, width: int = 512,
                 steps: int = 30, cfg: float = 4.0, shift: float = 3.0, seed: int = 0,
                 negative_prompt: str = "", image=None, strength: float = 0.6,
                 decode: bool = True):
        """Generate (T2I) or edit (I2I with `image` + strength in (0,1])."""
        single = isinstance(prompt, str)
        prompts = [prompt] if single else list(prompt)
        b = len(prompts)
        dev = self.device
        # latent spatial size: 8x downscale, multiple of 16 patch -> latent multiple of 8
        h8, w8 = height // 8, width // 8
        h8 = (h8 // 8) * 8
        w8 = (w8 // 8) * 8
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(b, 16, h8, w8, generator=gen).to(dev)

        ctx, mask = self.encode_text(prompts)
        uncond_ctx = uncond_mask = None
        if cfg > 1.0:
            neg = [negative_prompt] * b
            uncond_ctx, uncond_mask = self.encode_text(neg)

        z0_source = None
        if image is not None:
            from PIL import Image
            import numpy as np
            if isinstance(image, Image.Image):
                img = image.convert("RGB").resize((w8 * 8, h8 * 8))
                a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
                pix = torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)
                z0_source = self.vae.encode(pix)

        x = sample(self.dit, noise, ctx, mask, steps=steps, shift=shift,
                   t_start=(strength if z0_source is not None else 1.0),
                   guidance_scale=cfg, uncond_context=uncond_ctx, uncond_mask=uncond_mask,
                   z0_source=z0_source)
        if not decode:
            return x
        imgs = self.vae.decode(x)
        return imgs[0] if single else imgs
