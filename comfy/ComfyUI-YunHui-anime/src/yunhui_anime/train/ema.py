"""EMA (exponential moving average) of trainable parameters, with optional CPU offload.

EMA shadow can live on CPU (fp32) to save GPU memory; syncing happens every N steps.
"""
from __future__ import annotations

import torch


class EMA:
    def __init__(self, params, decay: float = 0.999, device=None, dtype=torch.float32, sync_every: int = 1):
        self.decay = decay
        self.params = list(params)
        self.sync_every = max(1, int(sync_every))
        self._step = 0
        self.shadow = []
        for p in self.params:
            t = p.detach().to(device=device, dtype=dtype).clone() if device is not None else p.detach().float().clone()
            self.shadow.append(t)

    @torch.no_grad()
    def update(self, force: bool = False):
        self._step += 1
        if not force and (self._step % self.sync_every) != 0:
            return
        d = self.decay
        for s, p in zip(self.shadow, self.params):
            pv = p.detach().to(s.device, dtype=s.dtype)
            s.mul_(d).add_(pv, alpha=1.0 - d)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "step": self._step, "shadow": [s.detach().cpu().clone() for s in self.shadow]}

    def load_state_dict(self, sd: dict):
        self.decay = sd.get("decay", self.decay)
        self._step = sd.get("step", 0)
        for s, v in zip(self.shadow, sd["shadow"]):
            s.copy_(v.to(s.device, dtype=s.dtype))
