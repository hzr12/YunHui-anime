"""Pretty training progress bar for YunHui-anime (tqdm-based, ANSI colors).

Renders a compact two-line HUD on a TTY, and degrades gracefully to a single
plain tqdm line when color/TTY is unavailable (log files, CI, redirected output).

Example (TTY):
  ┏━ YunHui-anime · 42.0% ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 42,000 / 100,000
  ┗  step/s 3.63  ·  ETA 4h27m  ·  loss 0.0842  ·  lr 0.012  ·  index 100%
"""
from __future__ import annotations

import sys
import time

from tqdm.auto import tqdm


def _format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds == float("inf"):
        return "--"
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s}s"


class PrettyProgress:
    """Colored tqdm wrapper with a clean postfix HUD."""

    ANSI = {
        "cyan": "\033[1;36m",
        "green": "\033[1;32m",
        "yellow": "\033[1;33m",
        "magenta": "\033[1;35m",
        "dim": "\033[2m",
        "reset": "\033[0m",
    }

    def __init__(self, total: int, initial: int = 0, desc: str = "YunHui-anime",
                 use_color: bool | None = None, disable: bool = False):
        self.total = max(1, int(total))
        self._tty = bool(getattr(sys.stderr, "isatty", lambda: False)())
        self.use_color = (self._tty if use_color is None else use_color) and not disable
        self.pbar = tqdm(
            total=self.total, initial=initial, desc=desc, unit="step",
            disable=disable, leave=True, dynamic_ncols=True,
            ascii=" ░▒▓█" if self.use_color else None,
            bar_format=("{desc} {percentage:5.1f}%|{bar:36}| {n_fmt}/{total_fmt} "
                        "[{elapsed}<{remaining}, {rate_fmt}]{postfix}" if self.use_color
                        else "{desc}: {percentage:5.1f}%|{bar:24}| {n_fmt}/{total_fmt} "
                             "[{elapsed}<{remaining}]{postfix}"),
        )
        self._t0 = time.monotonic()

    def set(self, step: int, *, loss: float, lr_muon: float, index_pct: str = "-",
            samples: int | None = None, grad_norm: float | None = None):
        rate = self.pbar.format_dict.get("rate") or 0.0
        eta = (self.total - step) / rate if rate > 0 else 0.0
        parts = [f"loss {loss:.4f}", f"lr {lr_muon:.3g}", f"idx {index_pct}"]
        if grad_norm is not None:
            parts.insert(0, f"gn {grad_norm:.2f}")
        if samples is not None:
            parts.insert(0, f"img {samples:,}")
        sep = f" {self.ANSI['dim']}·{self.ANSI['reset']} " if self.use_color else " · "
        delta = max(0, int(step) - self.pbar.n)
        self.pbar.set_postfix_str("  " + sep.join(parts), refresh=False)
        self.pbar.update(delta)  # single refresh
        # ensure rate/ETA are available even when called with delta=0
        if delta == 0:
            self.pbar.refresh()

    def close(self):
        self.pbar.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
