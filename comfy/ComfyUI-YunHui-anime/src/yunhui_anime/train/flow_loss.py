"""Flow matching (rectified flow) utilities for YunHui-anime.

    z0 (clean latent) --(1-t)--> x_t = (1 - t) * z0 + t * eps
    v = eps - z0   (target velocity)
    loss = mean((v_pred - v)^2) * w(t)

Time schedule: t ~ sigmoid(Normal(0,1)) (logit-normal), shifted by shift:
    t' = shift * t / (1 + (shift - 1) * t)
(shift=3.0, matching Anima/ComfyUI convention).
"""
from __future__ import annotations

import math
import torch


def sample_timesteps(batch: int, device, shift: float = 3.0, generator: torch.Generator | None = None,
                     logit_normal: bool = True) -> torch.Tensor:
    """Return t in (0,1) (after resolution shift)."""
    # generator may live on CPU (checkpoint-serializable); generate on its device then move
    gen_device = generator.device if generator is not None else device
    if logit_normal:
        z = torch.randn(batch, device=gen_device, generator=generator)
        t = torch.sigmoid(z).to(device)
    else:
        t = torch.rand(batch, device=gen_device, generator=generator).to(device)
    t = t.clamp(1e-5, 1 - 1e-5)
    if shift != 1.0:
        t = shift * t / (1.0 + (shift - 1.0) * t)
    return t


def make_noisy(z0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor | None = None):
    """x_t = (1-t) z0 + t eps; returns x_t, eps, target v."""
    if eps is None:
        eps = torch.randn_like(z0)
    tt = t.view(-1, *([1] * (z0.dim() - 1))).to(z0.dtype)
    x_t = (1.0 - tt) * z0 + tt * eps
    target = eps - z0
    return x_t, eps, target


def velocity_loss(v_pred: torch.Tensor, target: torch.Tensor,
                  weight: torch.Tensor | None = None) -> torch.Tensor:
    err = (v_pred.float() - target.float()).pow(2).mean(dim=[1, 2, 3])  # per-sample
    if weight is None:
        return err.mean()
    return (err * weight.float()).mean()


def sample_inference_timesteps(steps: int, device, shift: float = 3.0,
                               t_start: float = 1.0) -> torch.Tensor:
    """Descending t grid from t_start to 0 for Euler integration (uniform in shifted space).

    Note: training uses t' = shift*t/(1+(shift-1)t), so sampling becomes uniform in
    the *shifted* time.  Equivalent to diffusers FlowMatchEulerDiscreteScheduler
    with use_dynamic_shifting=False, shift=shift.
    """
    u = torch.linspace(0.0, 1.0, steps + 1, device=device)
    t = (shift * u) / (1.0 + (shift - 1.0) * u)
    t = t * t_start
    return t  # t[0]=t_start ... t[-1]=0


def euler_step(x: torch.Tensor, v: torch.Tensor, dt: float) -> torch.Tensor:
    return x + v * dt


@torch.no_grad()
def sample(model, noise: torch.Tensor | None, context: torch.Tensor,
           context_mask: torch.Tensor | None = None, steps: int = 30, shift: float = 3.0,
           t_start: float = 1.0, device="cpu", guidance_scale: float = 1.0,
           uncond_context: torch.Tensor | None = None,
           uncond_mask: torch.Tensor | None = None,
           z0_source: torch.Tensor | None = None, seed: int | None = None) -> torch.Tensor:
    """Euler sampling of the flow-matching velocity field. Returns final latent x_0.

    T2I: z0_source=None -> start at pure noise (x = noise at t=t_start; t_start=1).
    I2I (SDEdit): z0_source=latent of the source image -> start at
        x = (1-t_start)*z0_source + t_start*noise
      (t_start = "strength").  Integrate from t_start to 0.
    guidance_scale>1: needs uncond_context (empty-prompt adapter output, [B,L,C]);
    the combined velocity is v_uncond + g*(v_cond - v_uncond).
    """
    b = context.shape[0] if noise is None else noise.shape[0]
    if noise is None:
        if z0_source is None:
            raise ValueError("noise must be given for T2I")
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        noise = torch.randn(z0_source.shape, generator=g).to(z0_source.device)
    if z0_source is not None:
        x = (1.0 - t_start) * z0_source + t_start * noise
    else:
        x = noise
    ts = sample_inference_timesteps(steps, x.device, shift=shift, t_start=t_start)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        tt = t_cur.expand(b)
        v = model(x, tt, context, context_mask)
        if guidance_scale != 1.0 and uncond_context is not None:
            v_u = model(x, tt, uncond_context, uncond_mask)
            v = v_u + guidance_scale * (v - v_u)
        x = x + v * (t_next - t_cur)
    return x
