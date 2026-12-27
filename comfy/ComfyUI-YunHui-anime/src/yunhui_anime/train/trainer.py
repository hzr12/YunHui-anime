"""YunHui-anime trainer (single GPU: AMD W7900D 48GB / ROCm, 55GB RAM).

Deliberately dependency-light: DiT + Adapter + (frozen) VAE + (frozen) Spark encoder
are injectable, so the core loop is testable on CPU with tiny models/dummy data.

Flow:
    batch -> (pixel_values, input_ids, attention_mask)
    no_grad: z0 = VAE.encode(pixel_values)            [B,16,H/8,W/8]
             hidden = Spark.encode_ids(...)            [B,L,2048]
    context = adapter(hidden, mask)                    [B,L,1536]
    CFG dropout: 10% of rows -> context=0, mask=empty  (empty mask -> cross-attn output 0)
    t ~ logit-normal, shifted by shift (3.0)
    x_t = (1-t) z0 + t eps ; target = eps - z0
    v = dit(x_t, t, context, mask) ; loss = MSE(v, target)
    Muon(2D) + AdamW(1D) ; grad clip ; EMA
"""
from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from .flow_loss import make_noisy, sample_timesteps, velocity_loss, sample
from .optim import YunHuiOptimizer, cosine_factor
from .ema import EMA


class YunHuiTrainer:
    def __init__(self, dit, adapter, vae, text_encoder, collator=None,
                 device="cpu", amp_dtype=torch.bfloat16, grad_checkpoint=False,
                 batch_size=2, grad_accum=1, muon_lr=0.02, adamw_lr=1e-4,
                 weight_decay_muon=0.1, adamw_wd=0.01, warmup_steps=10, total_steps=100,
                 shift=3.0, cfg_dropout=0.1, max_grad_norm=1.0, seed=0, out_dir="out",
                 ema_decay=0.999, ema_sync_every=10, log_every=10, ckpt_every=50,
                 save_ema=True, text_encoder_eval=True,
                 compile_dit: bool = False, force_flash_sdpa: bool = False):
        self.dit = dit.to(device)
        self.adapter = adapter.to(device)
        self.vae = vae.to(device)
        self.text_encoder = text_encoder
        if text_encoder is not None and hasattr(text_encoder, "to"):
            try:
                text_encoder.to(device)
            except Exception:
                pass
        self.collator = collator
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.shift = float(shift)
        self.cfg_dropout = float(cfg_dropout)
        self.max_grad_norm = float(max_grad_norm)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.eta_log_every = int(log_every)
        self.ckpt_every = int(ckpt_every)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.epoch = 0
        self.save_ema = save_ema

        # freezing guarantees
        self.dit.requires_grad_(True)
        self.adapter.requires_grad_(True)
        self.vae.requires_grad_(False)
        if text_encoder is not None and hasattr(text_encoder, "parameters"):
            for p in text_encoder.parameters():
                p.requires_grad_(False)

        self.dit.gradient_checkpointing = bool(grad_checkpoint)
        self._force_flash_sdpa = bool(force_flash_sdpa)
        if self._force_flash_sdpa:
            self.dit._force_flash_sdpa = True
        if compile_dit and not grad_checkpoint:
            # Opt-in: compile only with grad_checkpoint=False (checkpointed recompute
            # + torch.compile on ROCm is not yet validated).
            self.dit = torch.compile(self.dit, mode="reduce-overhead", dynamic=True)
        self.dit.train()
        self.adapter.train()

        named = list(self.dit.named_parameters()) + [
            ("adapter." + k, v) for k, v in self.adapter.named_parameters() if v.requires_grad
        ]
        self._trainable_params = [p for _, p in named if p.requires_grad]
        # named_parameters on dit includes all; only trainable used
        self.opt = YunHuiOptimizer(
            [(k, v) for k, v in named if v.requires_grad],
            muon_lr=muon_lr, adamw_lr=adamw_lr, muon_wd=weight_decay_muon, adamw_wd=adamw_wd)
        self.ema = EMA([v for k, v in named if v.requires_grad], decay=ema_decay,
                       device="cpu", dtype=torch.float32, sync_every=ema_sync_every)

        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self._loss_acc = 0.0
        self._loss_count = 0

    # ------------------------------------------------------------------
    def _to_device(self, batch):
        out = {}
        if isinstance(batch, dict):
            for k, v in batch.items():
                out[k] = v.to(self.device) if torch.is_tensor(v) else v
        return out

    def _encode_latents_and_text(self, batch):
        """Frozen encoders. Returns z0 [B,16,h,w] and context [B,L,1536]+mask."""
        pixel = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attn_mask = batch["attention_mask"].to(self.device)
        with torch.no_grad():
            z0 = self.vae.encode(pixel)
            if not getattr(self, "_z0_reported", False):
                self._z0_reported = True
                lm = getattr(self.vae, "latents_mean", None)
                ls = getattr(self.vae, "latents_std", None)
                lm_s = f"{float(lm.mean()):.4f}" if lm is not None else "-"
                ls_s = f"{float(ls.mean()):.4f}" if ls is not None else "-"
                print(f"[z0] shape={tuple(z0.shape)} mean={float(z0.mean()):.4f} "
                      f"std={float(z0.std()):.4f} min={float(z0.min()):.4f} max={float(z0.max()):.4f} "
                      f"finite={bool(torch.isfinite(z0).all())} | "
                      f"mean_buf={lm_s} std_buf={ls_s}", flush=True)
        if self.text_encoder is not None:
            with torch.no_grad():
                hidden = self.text_encoder.encode_ids(input_ids, attn_mask)
            if hidden.dim() == 3:
                ctx = self.adapter(hidden, attn_mask.bool())
            else:
                ctx = hidden
        else:  # tests: batch already has context
            ctx = batch["context"].to(self.device)
            attn_mask = batch.get("context_mask", attn_mask).to(self.device)
        return z0, ctx, attn_mask.bool()

    def _drop_cfg(self, ctx, mask):
        if self.cfg_dropout <= 0:
            return ctx, mask
        b = ctx.shape[0]
        drop = torch.rand(b, generator=self.generator) < self.cfg_dropout
        if drop.any():
            ctx = ctx.clone()
            mask = mask.clone()
            ctx[drop] = 0.0
            mask[drop] = False
        return ctx, mask

    def training_step(self, batch) -> float:
        batch = self._to_device(batch)
        z0, ctx, mask = self._encode_latents_and_text(batch)
        ctx, mask = self._drop_cfg(ctx, mask)
        b = z0.shape[0]
        t = sample_timesteps(b, z0.device, shift=self.shift, generator=self.generator)
        x_t, eps, target = make_noisy(z0.float() if self.amp_dtype == torch.float32 else z0, t)
        # autocast: model params are fp32/bf16 per dtype; use autocast only for cuda bf16/fp16
        use_amp = self.device.type == "cuda" and self.amp_dtype in (torch.bfloat16, torch.float16)
        ac = torch.autocast("cuda", dtype=self.amp_dtype) if use_amp else nullcontext()
        # ROCm flash SDPA with an attention mask can produce NaN; mem_efficient is
        # numerically stable with masked cross/caption attention (probe: OK 0.000s).
        # Only force mem_efficient when gradient checkpointing is OFF: wrapping
        # sdpa_kernel() around checkpointed recomputation triggers a torch 2.16
        # CheckpointError (CPU/CUDA metadata mismatch on internal int64 scalars).
        # With grad_checkpoint=False (default) this backend is stable on ROCm.
        if getattr(self, "_force_flash_sdpa", False):
            base = getattr(self.dit, "_orig_mod", self.dit)
            base._force_flash_sdpa = True
        with ac:
            v = self.dit(x_t, t, ctx.to(x_t.dtype), mask)
            if "pixel_mask" in batch:
                # downsample valid mask to latent grid (8x) and apply to per-sample loss
                pm = batch["pixel_mask"]
                lat_m = F.interpolate(pm.to(z0.device), size=z0.shape[-2:], mode="area")
                lat_m = (lat_m > 0.5).float().expand_as(v)  # [B,16,h,w] broadcast over all latent channels
                err = (v.float() - target.float()).pow(2) * lat_m
                loss = (err.sum(dim=[1, 2, 3]) / lat_m.sum(dim=[1, 2, 3]).clamp_min(1.0)).mean()
            else:
                loss = velocity_loss(v.float(), target.float())
        return loss

    def _zero_grad(self):
        self.opt.zero_grad(set_to_none=True)

    def fit_step(self, batches) -> float:
        """One optimizer step over `batches` (grad-accumulated).

        Non-finite losses/gradients are skipped (no optimizer step) so a bad
        single sample never poisons weights; the first occurrence logs diagnostics.
        """
        self._zero_grad()
        total = 0.0
        n = 0
        bad = False
        for batch in batches:
            loss = self.training_step(batch) / self.grad_accum
            if not torch.isfinite(loss):
                bad = True
                if not getattr(self, "_nan_reported", False):
                    self._nan_reported = True
                    pv = batch.get("pixel_values")
                    print("[nan] non-finite loss at step", self.step,
                          "| pixel finite:", (torch.isfinite(pv).all().item() if pv is not None else "?"),
                          "| pixel min/max:", (float(pv.min()), float(pv.max())) if pv is not None else "?",
                          flush=True)
                    try:
                        with torch.no_grad():
                            z0, ctx, mask = self._encode_latents_and_text(batch)
                            print("[nan] z0 finite:", torch.isfinite(z0).all().item(),
                                  "min/max:", (float(z0.min()), float(z0.max())),
                                  "| ctx finite:", torch.isfinite(ctx).all().item(),
                                  "min/max:", (float(ctx.min()), float(ctx.max())),
                                  "| mask true:", int(mask.sum()), "/", mask.numel(), flush=True)
                            b = z0.shape[0]
                            t = sample_timesteps(b, z0.device, shift=self.shift, generator=self.generator)
                            x_t, eps, target = make_noisy(z0.float(), t)
                            print("[nan] t:", t.tolist(), "eps finite:", torch.isfinite(eps).all().item(),
                                  "target finite:", torch.isfinite(target).all().item(), flush=True)
                            with torch.autocast("cuda", dtype=self.amp_dtype) if (self.device.type == "cuda" and self.amp_dtype in (torch.bfloat16, torch.float16)) else __import__("contextlib").nullcontext():
                                v = self.dit(x_t, t, ctx.to(x_t.dtype), mask)
                            print("[nan] v finite:", torch.isfinite(v).all().item(),
                                  "min/max:", (float(v.min()), float(v.max())), flush=True)
                    except Exception as e:
                        print("[nan] diagnostic failed:", type(e).__name__, str(e)[:200], flush=True)
                break
            loss.backward()
            total += float(loss.detach().cpu())
            n += 1
        gn = torch.nn.utils.clip_grad_norm_(
            self._trainable_params, self.max_grad_norm) if self.max_grad_norm and self.max_grad_norm > 0 else None
        grad_norm = float(gn) if gn is not None else None
        self._last_grad_norm = grad_norm
        if bad or (grad_norm is not None and not math.isfinite(grad_norm)):
            if not getattr(self, "_nan_reported", False):
                self._nan_reported = True
                print(f"[nan] non-finite grad_norm={grad_norm} at step {self.step}; skipping optimizer step", flush=True)
            self._zero_grad()
            return float("nan")
        # schedule (linear warmup then cosine on base lr)
        factor = cosine_factor(self.step, self.total_steps, self.warmup_steps)
        self.opt.scale_lrs(factor)
        self.opt.step()
        self.step += 1
        self.ema.update()
        self._loss_acc += total
        self._loss_count += 1
        return total

    # ------------------------------------------------------------------
    def trainable_state(self) -> dict:
        sd = {}
        for k, v in self.dit.state_dict().items():
            sd["dit." + k] = v.detach().to("cpu", torch.bfloat16)
        for k, v in self.adapter.state_dict().items():
            sd["adapter." + k] = v.detach().to("cpu", torch.bfloat16)
        return sd

    def ema_state(self) -> dict:
        sd = {}
        for (k, _), s in zip([(k, v) for k, v in list(self.dit.named_parameters()) +
                              [("adapter." + k, v) for k, v in self.adapter.named_parameters()]
                              if v.requires_grad], self.ema.shadow):
            sd[k] = s.detach().to("cpu", torch.bfloat16)
        return sd

    def state_dict(self) -> dict:
        import base64
        st = self.generator.get_state()
        rng_b64 = base64.b64encode(st.numpy().tobytes()).decode("ascii") if st.numel() else ""
        return {"step": self.step, "epoch": self.epoch, "rng_b64": rng_b64}

    def save(self, out_dir=None, step=None) -> dict:
        from .checkpoint import save_checkpoint
        out_dir = Path(out_dir or self.out_dir / f"ckpt-{self.step if step is None else step}")
        meta = save_checkpoint(
            out_dir, model_state=self.trainable_state(),
            step=self.step if step is None else step, trainer_state=self.state_dict(),
            optimizer_state=self.opt.state_dict(),
            ema_state=self.ema_state() if self.save_ema else None,
            extra_meta={"model_name": getattr(self.dit.config, "model_name", "YunHui-anime"),
                        "dit": self.dit.config.to_dict() if hasattr(self.dit.config, "to_dict") else {},
                        "adapter": self.adapter.config.to_dict() if hasattr(self.adapter.config, "to_dict") else {},
                        "step": self.step})
        return meta

    def load(self, ckpt_dir: str, load_ema: bool = False):
        from safetensors.torch import load_file
        import json
        ckpt_dir = Path(ckpt_dir)
        sd = load_file(str(ckpt_dir / "model.safetensors"))
        # Accept both prefixed ("dit.*"/"adapter.*") and bare DiT keys from
        # older/exported checkpoints.
        dit_sd = {k[4:]: sd.pop(k) for k in list(sd) if k.startswith("dit.")}
        ad_sd = {k[8:]: sd.pop(k) for k in list(sd) if k.startswith("adapter.")}
        if not dit_sd:  # bare DiT keys, e.g. "blocks.0.adaln_in.weight"
            for k in list(sd):
                if not k.startswith("adapter."):
                    dit_sd[k] = sd.pop(k)
        cur_d = self.dit.state_dict()
        cur_a = self.adapter.state_dict()
        for k, v in list(dit_sd.items()):
            if k in cur_d:
                dit_sd[k] = v.to(cur_d[k].dtype)
            else:
                dit_sd.pop(k)
        for k, v in list(ad_sd.items()):
            if k in cur_a:
                ad_sd[k] = v.to(cur_a[k].dtype)
            else:
                ad_sd.pop(k)
        missing_d = self.dit.load_state_dict(dit_sd, strict=False)
        missing_a = self.adapter.load_state_dict(ad_sd, strict=False)
        print(f"[resume] loaded model: dit missing/unexpected="
              f"{len(missing_d.missing_keys)}/{len(missing_d.unexpected_keys)}, "
              f"adapter missing/unexpected={len(missing_a.missing_keys)}/{len(missing_a.unexpected_keys)}",
              flush=True)
        ts = json.loads((ckpt_dir / "trainer_state.json").read_text())
        self.step = int(ts.get("step", 0))
        self.epoch = int(ts.get("epoch", 0))
        if ts.get("rng_b64"):
            try:
                import base64
                raw = base64.b64decode(ts["rng_b64"])
                self.generator.set_state(torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone())
            except Exception:
                pass
        # restore optimizer state (Muon momentum + AdamW m/v) for seamless stage continuation
        mfile = ckpt_dir / "optimizer_muon.safetensors"
        if mfile.exists():
            msd = load_file(str(mfile))
            muon_params = list(self.opt.muon.param_groups[0]["params"]) if self.opt.muon else []
            state = self.opt.muon.state if self.opt.muon else {}
            for idx, p_ in enumerate(muon_params):
                key = f"{idx}.momentum_buffer"
                if key in msd:
                    st = state.setdefault(p_, {})
                    st["momentum_buffer"] = msd[key].to(p_.device, dtype=p_.dtype)
        afile = ckpt_dir / "optimizer_adamw.safetensors"
        if afile.exists():
            asd = load_file(str(afile))
            adamw_params = list(self.opt.adamw.param_groups[0]["params"]) if self.opt.adamw else []
            state = self.opt.adamw.state if self.opt.adamw else {}
            for idx, p_ in enumerate(adamw_params):
                st = state.setdefault(p_, {})
                for suffix in ("exp_avg", "exp_avg_sq"):
                    key = f"{idx}.{suffix}"
                    if key in asd:
                        st[suffix] = asd[key].to(p_.device, dtype=p_.dtype)
                st["step"] = asd["step"].reshape(-1)[0].clone() if "step" in asd else torch.tensor(float(self.step))
        if load_ema and (ckpt_dir / "ema.safetensors").exists():
            esd = load_file(str(ckpt_dir / "ema.safetensors"))
            named = [k for k, v in list(self.dit.named_parameters()) +
                     [("adapter." + k, v) for k, v in self.adapter.named_parameters()]
                     if v.requires_grad]
            for name, shadow in zip(named, self.ema.shadow):
                if name in esd:
                    shadow.copy_(esd[name].to(shadow.device, dtype=shadow.dtype))
            print(f"[resume] restored optimizer state + EMA from {ckpt_dir}", flush=True)
        return ts

    # ------------------------------------------------------------------
    def run(self, batches_iter):
        """Simple loop: `batches_iter` yields pre-formed list (length grad_accum) of batches."""
        t0 = time.time()
        for step_batches in batches_iter:
            loss = self.fit_step(step_batches)
            if self.step % self.eta_log_every == 0:
                print(f"[train] step {self.step} loss {loss:.4f} elapsed {time.time()-t0:.1f}s")
            if self.ckpt_every and self.step % self.ckpt_every == 0:
                print(f"[train] saving ckpt at {self.step}")
                self.save()
        return self.step
