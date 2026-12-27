"""Collator + pipeline glue: images/text -> tensors for YunHuiTrainer."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Collator:
    tokenizer: object
    max_length: int = 64

    def __call__(self, samples: list[dict]) -> dict:
        """samples: list of {"image": PIL.Image, "caption": str}.

        Supports mixed resolutions within one batch: each image is scaled to its own
        (H,W) (multiple of 16), then all are padded to the batch max (H,W) with -1
        and a `pixel_mask` [B,1,H,W] marks valid regions.  VAE + DiT process the
        padded tensor; the loss masks out padded latent positions.
        """
        import numpy as np
        imgs = []
        for s in samples:
            img = s["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
            imgs.append(torch.from_numpy(a).permute(2, 0, 1))
        max_h = max(im.shape[-2] for im in imgs)
        max_w = max(im.shape[-1] for im in imgs)
        # pad up to multiple of 16 so latent(H/8) is divisible by patch_size=2
        max_h = ((max_h + 15) // 16) * 16
        max_w = ((max_w + 15) // 16) * 16
        B = len(imgs)
        pixel_values = torch.full((B, 3, max_h, max_w), -1.0, dtype=torch.float32)
        pixel_mask = torch.zeros((B, 1, max_h, max_w), dtype=torch.float32)
        for i, im in enumerate(imgs):
            h, w = im.shape[-2:]
            pixel_values[i, :, :h, :w] = im
            pixel_mask[i, :, :h, :w] = 1.0
        captions = [s["caption"] for s in samples]
        enc = self.tokenizer(captions, padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt")
        return {"pixel_values": pixel_values, "pixel_mask": pixel_mask,
                "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
