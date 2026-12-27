"""Optional SwanLab logging callback for YunHui-anime training.

Never required: if swanlab is not installed, or SWANLAB_MODE=disabled, or no API key
is configured, all methods are no-ops and training proceeds normally.

Setup (only if you want cloud experiment tracking):
    pip install swanlab
    swanlab login                     # or export SWANLAB_API_KEY=...
    export SWANLAB_MODE=online        # default: local  (offline / disabled also valid)
    export SWANLAB_PROJECT=YunHui-anime

Logged metrics (per optimizer step):
    train/loss, train/lr_muon, train/lr_adamw, train/step_time_s
    data/index_progress, ckpt/last_step, ...
Config: model dims, batch, lr, optimizer, data ratios, etc.
"""
from __future__ import annotations

import os
import time


class SwanLabLogger:
    def __init__(self, cfg: dict | None = None, project: str | None = None,
                 run_name: str | None = None, mode: str | None = None):
        self.enabled = False
        self.run = None
        self._last_t = time.monotonic()
        self.mode = mode or os.environ.get("SWANLAB_MODE", "local")
        if self.mode == "disabled":
            return
        try:
            import swanlab
        except ImportError:
            print("[swanlab] not installed; skipping (training unaffected)")
            return
        try:
            # online mode needs credentials; if missing, fall back to local
            effective_mode = self.mode
            if effective_mode == "online" and not (os.environ.get("SWANLAB_API_KEY")
                                                   or os.path.exists(os.path.expanduser("~/.swanlab"))):
                print("[swanlab] no API key found; falling back to mode=local")
                effective_mode = "local"
            proj = project or os.environ.get("SWANLAB_PROJECT", "YunHui-anime")
            self.run = swanlab.init(
                project=proj,
                name=run_name,
                mode=effective_mode,
                config=cfg or {},
            )
            self.enabled = True
            print(f"[swanlab] enabled mode={effective_mode} project={proj}")
        except Exception as e:  # noqa: BLE001
            print(f"[swanlab] init failed ({type(e).__name__}: {e}); training continues")

    def log(self, metrics: dict, step: int | None = None):
        if not self.enabled:
            return
        try:
            self.run.log(metrics, step=step)
        except Exception as e:  # noqa: BLE001
            print(f"[swanlab] log failed: {type(e).__name__}: {e}")

    def log_step(self, step: int, loss: float, lr_muon: float, lr_adamw: float,
                 extra: dict | None = None):
        now = time.monotonic()
        dt = now - self._last_t
        self._last_t = now
        data = {"train/loss": float(loss),
                "train/lr_muon": float(lr_muon),
                "train/lr_adamw": float(lr_adamw),
                "train/step_time_s": float(dt)}
        if extra:
            data.update(extra)
        self.log(data, step=step)

    def finish(self):
        if not self.enabled:
            return
        try:
            self.run.finish()
        except Exception:
            pass
        self.enabled = False
