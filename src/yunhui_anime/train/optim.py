"""Muon (2D hidden weights) + AdamW (1D / small params) hybrid optimizer for YunHui-anime.

  * Muon: torch.optim.Muon (PyTorch >= 2.9; verified present in 2.10.0, 2.12.0, 2.16.0).
          Only accepts 2D parameters.  Keeps one momentum buffer per param (bf16 if grad bf16).
  * AdamW: everything else (RMSNorm 1D weights, biases).
  * One wrapper `YunHuiOptimizer` exposes .step()/.zero_grad()/.state_dict()/.load_state_dict()
    and parametrizes lr via get_lr/set_lr for cosine scheduling.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def build_param_groups(named_params: Iterable[tuple[str, torch.nn.Parameter]],
                       muon_lr: float = 0.02, adamw_lr: float = 1e-4,
                       muon_wd: float = 0.1, adamw_wd: float = 0.01,
                       muon_momentum: float = 0.95, muon_ns_steps: int = 5,
                       adjust_lr_fn: str = "match_rms_adamw"):
    """Split params: 2D -> Muon group, others -> AdamW group."""
    muon, adamw = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim == 2:
            muon.append(p)
        else:
            adamw.append(p)
    groups = []
    if muon:
        groups.append({"params": muon, "lr": muon_lr, "weight_decay": muon_wd,
                       "use_muon": True, "momentum": muon_momentum})
    if adamw:
        groups.append({"params": adamw, "lr": adamw_lr, "weight_decay": adamw_wd, "use_muon": False})
    return groups, muon, adamw


class YunHuiOptimizer:
    """Thin wrapper holding a torch.optim.Muon and a torch.optim.AdamW."""

    def __init__(self, named_params, muon_lr=0.02, adamw_lr=1e-4, muon_wd=0.1, adamw_wd=0.01,
                 muon_momentum=0.95, muon_ns_steps=5, adjust_lr_fn="match_rms_adamw",
                 adamw_betas=(0.9, 0.95), adamw_eps=1e-8):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon is not available in this torch build "
                               "(need PyTorch >= 2.9 with Muon).")
        groups, muon, adamw = build_param_groups(
            named_params, muon_lr=muon_lr, adamw_lr=adamw_lr, muon_wd=muon_wd,
            adamw_wd=adamw_wd, muon_momentum=muon_momentum, muon_ns_steps=muon_ns_steps,
            adjust_lr_fn=adjust_lr_fn)
        self._muon_params = muon
        self._adamw_params = adamw
        self.muon = None
        self.adamw = None
        if muon:
            self.muon = torch.optim.Muon(muon, lr=muon_lr, weight_decay=muon_wd, momentum=muon_momentum,
                                         nesterov=True, ns_steps=muon_ns_steps, adjust_lr_fn=adjust_lr_fn)
        if adamw:
            self.adamw = torch.optim.AdamW(adamw, lr=adamw_lr, weight_decay=adamw_wd,
                                           betas=adamw_betas, eps=adamw_eps)
        self.param_groups = []
        if self.muon is not None:
            self.param_groups += self.muon.param_groups
        if self.adamw is not None:
            self.param_groups += self.adamw.param_groups
        self._base_lrs = [g["lr"] for g in self.param_groups]

    # ------------------------------------------------------------------
    def step(self, closure=None):
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()

    def zero_grad(self, set_to_none: bool = True):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def scale_lrs(self, factor: float):
        """Set all lr = base_lr * factor (used by cosine schedule)."""
        for g, b in zip(self.param_groups, self._base_lrs):
            g["lr"] = b * factor

    @property
    def lr_now(self):
        return self.param_groups[0]["lr"]

    def state_dict(self) -> dict:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "base_lrs": self._base_lrs,
        }

    def load_state_dict(self, sd: dict):
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        if self.adamw is not None and sd.get("adamw") is not None:
            self.adamw.load_state_dict(sd["adamw"])
        self._base_lrs = sd.get("base_lrs", self._base_lrs)
        self.param_groups = []
        if self.muon is not None:
            self.param_groups += self.muon.param_groups
        if self.adamw is not None:
            self.param_groups += self.adamw.param_groups


def cosine_factor(step: int, total: int, warmup: int = 0) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if total <= warmup:
        return 1.0
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * prog))
