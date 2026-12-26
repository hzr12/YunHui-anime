"""Collator + pipeline glue: images/text -> tensors for YunHuiTrainer."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Collator:
    tokenizer: object
    max_length: int = 64

    def __call__(self, samples: list[dict]) -> dict:
        """samples: list of {"image": PIL.Image, "caption": str}."""
        import numpy as np
        imgs = []
        for s in samples:
            img = s["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
            imgs.append(torch.from_numpy(a).permute(2, 0, 1))
        pixel_values = torch.stack(imgs)
        captions = [s["caption"] for s in samples]
        enc = self.tokenizer(captions, padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt")
        return {"pixel_values": pixel_values, "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"]}
