"""YunHui-anime training entry (single GPU, upstream ROCm).

Usage (cloud, AMD W7900D):
    export HF_ENDPOINT=https://hf-mirror.com        # public assets (datasets, Spark, VAE)
    export HF_TOKEN=hf_xxx                            # optional; only if you access HF gated repos locally
    export MODELSCOPE_TOKEN=ms_xxx                    # upload ckpts & exported models
    export YH_CLOUD_REPO=<username>/YunHui-anime       # ModelScope model repo
    python scripts/train.py --config configs/stage1_256.yaml

Automatic cloud checkpointing:
  * every `ckpt_every` steps OR `ckpt_minutes` minutes, saves locally and uploads to
    `YH_CLOUD_REPO` (ModelScope, or `--cloud-repo`), publishing `ckpts/latest.json`;
  * SIGTERM / SIGINT triggers a final synchronous save+upload before exit;
  * `--resume auto` fetches `ckpts/latest.json` from the hub and downloads the matching
    checkpoint automatically; `--resume <local-dir>` resumes locally.
  * older local checkpoint dirs are pruned after a verified upload (to fit 25GB disk).

Dummy smoke (no downloads, CPU):
    python scripts/train.py --config configs/smoke_dummy.yaml --smoke-dummy
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402

from yunhui_anime.models.dit import YunHuiDiT, DiTConfig  # noqa: E402
from yunhui_anime.models.text_adapter import SparkTextAdapter, TextAdapterConfig  # noqa: E402


def build_model(cfg: dict):
    m = cfg.get("model", {})
    dit = YunHuiDiT(DiTConfig(
        hidden_size=m.get("hidden_size", 1536), depth=m.get("depth", 30),
        num_heads=m.get("num_heads", 24), mlp_hidden=m.get("mlp_hidden", 6144),
        context_dim=m.get("context_dim", 1536), adaln_hidden=m.get("adaln_hidden", 256),
        patch_size=m.get("patch_size", 2), in_channels=m.get("in_channels", 16),
    ))
    a = cfg.get("adapter", {})
    adapter = SparkTextAdapter(TextAdapterConfig(
        input_dim=a.get("input_dim", 2048), hidden_dim=a.get("hidden_dim", 2048),
        layers=a.get("layers", 2), num_heads=a.get("num_heads", 8),
        mlp_hidden=a.get("mlp_hidden", 4096), out_dim=a.get("out_dim", 1536),
    ))
    return dit, adapter


def smoke_dummy(trainer, steps: int, gpt_like_tokens: int = 12):
    """Tiny random batch so the loop can be exercised without weights/data."""
    b = {"pixel_values": torch.randn(2, 3, 64, 64),
         "input_ids": torch.randint(0, 64, (2, gpt_like_tokens)),
         "attention_mask": torch.ones(2, gpt_like_tokens, dtype=torch.long)}
    for _ in range(steps):
        loss = trainer.fit_step([b])
        print(f"[smoke] step {trainer.step} loss {loss:.4f}")
    return trainer


class CloudCheckpointer:
    """Owns periodic local + remote checkpointing, upload retries and cleanup."""

    def __init__(self, trainer, args, cfg):
        from yunhui_anime.train.checkpoint import HubStore
        self.trainer = trainer
        self.args = args
        tcfg = cfg.get("train", {})
        self.minutes = float(tcfg.get("ckpt_minutes", 20))
        self.keep_local = int(tcfg.get("keep_local_ckpts", 1))
        repo = args.cloud_repo or os.environ.get("YH_CLOUD_REPO")
        self.store = None
        if repo:
            backend = args.cloud_backend or os.environ.get("YH_CLOUD_BACKEND", "modelscope")
            if backend == "modelscope":
                from yunhui_anime.train.modelscope_store import ModelScopeStore
                self.store = ModelScopeStore(repo, token=os.environ.get("MODELSCOPE_TOKEN"))
            elif backend == "hf":
                self.store = HubStore(repo, repo_type="model",
                                      token=args.hf_token or os.environ.get("HF_TOKEN"),
                                      endpoint=os.environ.get("HF_ENDPOINT"))
            else:
                raise ValueError(f"unknown cloud backend {backend}")
        self._last_save = time.monotonic()
        self._saving = False

    def should_save(self) -> bool:
        tr = self.trainer
        by_step = tr.ckpt_every and tr.step % tr.ckpt_every == 0
        by_time = self.minutes > 0 and (time.monotonic() - self._last_save) >= self.minutes * 60
        return bool(by_step or by_time)

    def save(self, force: bool = False):
        if self._saving:
            return
        self._saving = True
        tr = self.trainer
        try:
            ckpt = Path(tr.out_dir) / f"ckpt-{tr.step}"
            meta = tr.save()  # writes model/optimizer/ema/trainer_state/meta.json atomically
            self._last_save = time.monotonic()
            uploaded = False
            if self.store is not None:
                try:
                    self.store.upload_ckpt(ckpt, tr.step, retries=3)
                    print(f"[cloud-ckpt] step {tr.step} uploaded to {self.store.repo_id}", flush=True)
                    uploaded = True
                except Exception as e:
                    print(f"[cloud-ckpt] upload FAILED (local ckpt kept): {type(e).__name__}: {e}",
                          flush=True)
            # prune old local checkpoints only after successful upload (or > keep_local)
            self._prune_local(uploaded)
        finally:
            self._saving = False

    def _prune_local(self, uploaded: bool):
        root = Path(self.trainer.out_dir)
        dirs = sorted([d for d in root.glob("ckpt-*") if d.is_dir()],
                      key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1)
        keep = self.keep_local if uploaded else max(self.keep_local, 1)
        # never delete the current step's dir
        for d in dirs[:-keep]:
            if d.name == f"ckpt-{self.trainer.step}":
                continue
            print(f"[cloud-ckpt] removing old local {d.name}", flush=True)
            shutil.rmtree(d, ignore_errors=True)


def _install_signal_handlers(ckpointer: CloudCheckpointer):
    def _handler(signum, frame):
        print(f"[train] signal {signum} received; saving final checkpoint...", flush=True)
        try:
            ckpointer.save(force=True)
        finally:
            raise SystemExit(0)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass


def _resolve_resume(args, trainer):
    """Return local path to resume from, or None.  `--resume auto` pulls from hub."""
    r = args.resume
    if not r or r == "none":
        return None
    if r == "auto":
        repo = args.cloud_repo or os.environ.get("YH_CLOUD_REPO")
        backend = args.cloud_backend or os.environ.get("YH_CLOUD_BACKEND", "modelscope")
        if not repo:
            raise RuntimeError("--resume auto requires YH_CLOUD_REPO or --cloud-repo")
        if backend == "modelscope":
            from yunhui_anime.train.modelscope_store import ModelScopeStore
            store = ModelScopeStore(repo, token=os.environ.get("MODELSCOPE_TOKEN"))
        elif backend == "hf":
            from yunhui_anime.train.checkpoint import HubStore
            store = HubStore(repo, repo_type="model", token=args.hf_token or os.environ.get("HF_TOKEN"),
                             endpoint=os.environ.get("HF_ENDPOINT"))
        else:
            raise ValueError(f"unknown cloud backend {backend}")
        latest = store.read_latest()
        if not latest or "step" not in latest:
            # First run on a fresh ModelScope repo: no checkpoint yet -> train from scratch.
            # checkpoints will be uploaded every ckpt_every / ckpt_minutes from now on.
            print(f"[resume] no ckpts/latest.json in {repo}; starting from scratch", flush=True)
            return None
        step = int(latest["step"])
        local = Path(trainer.out_dir) / f"ckpt-{step}"
        if not (local / "model.safetensors").exists():
            print(f"[resume] downloading ckpt-{step} from {repo}...", flush=True)
            # snapshot_download mirrors the repo path: <tmp>/ckpts/ckpt-<step>/...
            tmp_dl = Path(trainer.out_dir) / "_resume_dl"
            store.download_folder(f"ckpts/ckpt-{step}", tmp_dl)
            src = tmp_dl / "ckpts" / f"ckpt-{step}"
            if src.exists():
                local.parent.mkdir(parents=True, exist_ok=True)
                if local.exists():
                    import shutil
                    shutil.rmtree(local)
                shutil.move(str(src), str(local))
                # clean empty temp tree
                import shutil as _sh
                _sh.rmtree(tmp_dl, ignore_errors=True)
        from yunhui_anime.train.checkpoint import verify_checkpoint
        ok, bad = verify_checkpoint(local)
        if not ok:
            raise RuntimeError(f"downloaded checkpoint failed verification: {bad[:5]}")
        return str(local)
    return r


def real_loop(cfg: dict, trainer, args):
    from yunhui_anime.data.mixture import BucketMixtureStream
    from yunhui_anime.data.collate import Collator

    ckpointer = CloudCheckpointer(trainer, args, cfg)
    _install_signal_handlers(ckpointer)

    # Optional SwanLab tracking (SWANLAB_MODE=disabled|local|offline|online)
    tcfg_sw = cfg.get("train", {})
    sw_cfg = {"model": cfg.get("model", {}), "adapter": cfg.get("adapter", {}),
              "train": {k: v for k, v in tcfg_sw.items() if k != "out_dir"},
              "data": cfg.get("data", {})}
    sw = None
    if os.environ.get("SWANLAB_MODE", "local") != "disabled":
        from yunhui_anime.train.swanlab_cb import SwanLabLogger
        sw = SwanLabLogger(cfg=sw_cfg, run_name=args.swanlab_name)
        if sw.enabled:
            sw.log({"data/live_index": os.environ.get("LIVE_INDEX", "0"),
                    "data/nl_ratio": os.environ.get("NL_RATIO", "0.35"),
                    "data/nl_e621_ratio": os.environ.get("NL_E621_RATIO", "0.15")}, step=0)

    xcfg = cfg.get("data", {})
    idx_dir = args.index_dir or xcfg.get("index_dir", "out/index")
    nl_ratio = xcfg.get("nl_ratio", os.environ.get("NL_RATIO"))
    nl_e621 = xcfg.get("nl_e621_ratio", os.environ.get("NL_E621_RATIO"))
    # LIVE_INDEX=1: index built in RAM concurrently with training, zero disk.
    # essence NL captions come straight from tar triples (no 40GB index).
    if os.environ.get("LIVE_INDEX") == "1":
        from yunhui_anime.data.live_stream import LiveTrainingStream
        ds = LiveTrainingStream(
            sources=("danbooru2026", "gelbooru2026"),
            targets={"sfw": xcfg.get("sfw_target", 3_000_000),
                     "nsfw": xcfg.get("nsfw_target", 2_500_000)},
            nl_ratio=float(nl_ratio) if nl_ratio is not None else 0.35,
            nl_e621_ratio=float(nl_e621) if nl_e621 is not None else 0.15,
            include_essence=(os.environ.get("INCLUDE_ESSENCE", "1") == "1"),
            max_side=xcfg.get("max_side", 1024),
            max_pixels=xcfg.get("max_pixels", 1024 * 1024),
            seed=xcfg.get("seed", 0),
            resolutions=xcfg.get("mixed_resolutions"),
            resolution_weights=xcfg.get("resolution_weights"))
        ds.start()
        print(f"[live-stream] zero-disk index+training; targets={ds.targets} "
              f"nl_ratio={ds.nl_ratio} nl_e621_ratio={ds.nl_e621_ratio}", flush=True)
    else:
        ds = BucketMixtureStream(idx_dir,
                                 sfw_target=xcfg.get("sfw_target", 3_000_000),
                                 nsfw_target=xcfg.get("nsfw_target", 2_500_000),
                                 max_side=xcfg.get("max_side", 1024),
                                 max_pixels=xcfg.get("max_pixels", 1024 * 1024),
                                 seed=xcfg.get("seed", 0),
                                 nl_ratio=(float(nl_ratio) if nl_ratio is not None else None),
                                 nl_e621_ratio=(float(nl_e621) if nl_e621 is not None else None))
    coll = Collator(tokenizer=trainer.text_encoder.tokenizer,
                    max_length=xcfg.get("text_max_length", 64))
    # Prefetch samples on a background thread so network Range reads + PIL decode
    # overlap with GPU compute (mathematically identical sample order).
    import queue, threading
    _SENTINEL = object()
    _q = queue.Queue(maxsize=max(4, 2 * trainer.grad_accum))
    _base_it = iter(ds)
    _err_box = []

    def _prefetch_worker():
        try:
            for _s in _base_it:
                _q.put(_s)
        except BaseException as _e:
            _err_box.append(_e)
        finally:
            _q.put(_SENTINEL)

    _t = threading.Thread(target=_prefetch_worker, name="data-prefetch", daemon=True)
    _t.start()

    def _next_sample():
        _item = _q.get()
        if _item is _SENTINEL:
            if _err_box:
                raise _err_box[0]
            raise StopIteration
        return _item

    it = _next_sample  # callable, not iterator; use it() below
    grad_accum = trainer.grad_accum
    done = False

    from yunhui_anime.train.progress import PrettyProgress
    pbar = PrettyProgress(total=trainer.total_steps, initial=trainer.step,
                          desc="✦ YunHui-anime")
    while not done and trainer.step < trainer.total_steps:
        batches = []
        for _ in range(grad_accum):
            samples = []
            for _ in range(trainer.batch_size):
                try:
                    s = it()
                except StopIteration:
                    done = True
                    break
                samples.append({"image": s["image"], "caption": s["caption"]})
            if not samples:
                break
            batches.append(coll(samples))
        if not batches:
            break
        loss = trainer.fit_step(batches)
        if sw is not None and sw.enabled:
            lrs = [g["lr"] for g in trainer.opt.param_groups]
            sw.log_step(trainer.step, loss,
                        lrs[0] if lrs else 0.0,
                        lrs[-1] if len(lrs) > 1 else 0.0)
        lrs = [g["lr"] for g in trainer.opt.param_groups]
        pbar.set(trainer.step, loss=loss,
                 lr_muon=lrs[0] if lrs else 0.0,
                 index_pct=f"{ds.index.progress:.0%}" if hasattr(ds, "index") else "-",
                 grad_norm=getattr(trainer, "_last_grad_norm", None))
        if trainer.step % trainer.eta_log_every == 0:
            print(f"[train] step {trainer.step}/{trainer.total_steps} loss {loss:.4f} "
                  f"lr {trainer.opt.lr_now:.3g}", flush=True)
        if ckpointer.should_save():
            ckpointer.save()
    pbar.close()
    ckpointer.save(force=True)  # final checkpoint at end of run
    if sw is not None:
        sw.finish()
    return trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_256.yaml")
    ap.add_argument("--smoke-dummy", action="store_true", help="random tiny data, no weights")
    ap.add_argument("--resume", default=None, help="'auto' pulls latest from hub; or local ckpt dir")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--cloud-repo", default=None, help="ModelScope/HF repo id for cloud ckpts (or YH_CLOUD_REPO)")
    ap.add_argument("--cloud-backend", choices=["modelscope", "hf"], default=None,
                    help="cloud backend (default modelscope; env YH_CLOUD_BACKEND)")
    ap.add_argument("--swanlab-name", default=None, help="SwanLab run name")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--assets", default="assets")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tcfg = cfg.get("train", {})

    dit, adapter = build_model(cfg)

    if args.smoke_dummy:
        from yunhui_anime.testing import DummyVAE, DummySpark
        from yunhui_anime.train.trainer import YunHuiTrainer
        # The dummy encoders match the tiny smoke config's dimensions.  Passing
        # None here used to crash on vae.to(device) before the first step.
        vae = DummyVAE()
        spark = DummySpark(dim=cfg.get("adapter", {}).get("input_dim", 64))
        tr = YunHuiTrainer(dit, adapter, vae, spark, device="cpu",
                           amp_dtype=torch.float32, total_steps=tcfg.get("total_steps", 20),
                           warmup_steps=tcfg.get("warmup_steps", 5), ckpt_every=0,
                           out_dir=str(Path(args.assets) / "smoke_run"))
        smoke_dummy(tr, steps=tcfg.get("total_steps", 20))
        print("smoke done")
        return

    # ---- real run ------------------------------------------------------
    from yunhui_anime.models.vae import QwenImageVAE
    from yunhui_anime.text.spark_hf import SparkHFBackend
    from yunhui_anime.train.trainer import YunHuiTrainer

    device = tcfg.get("device", "cuda")
    vae = QwenImageVAE.from_pretrained(str(Path(args.assets) / "qwen_image" / "vae"),
                                       dtype=torch.bfloat16, device=device)
    spark = SparkHFBackend(model_id=str(Path(args.assets) / "spark"),
                           device=device, dtype=torch.bfloat16,
                           max_length=tcfg.get("text_max_length", 64))
    tr = YunHuiTrainer(
        dit, adapter, vae, spark, device=device,
        amp_dtype=torch.bfloat16 if tcfg.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16,
        grad_checkpoint=tcfg.get("grad_checkpoint", True),
        batch_size=tcfg.get("batch_size", 1), grad_accum=tcfg.get("grad_accum", 8),
        muon_lr=tcfg.get("muon_lr", 0.02), adamw_lr=tcfg.get("adamw_lr", 1e-4),
        warmup_steps=tcfg.get("warmup_steps", 1000),
        total_steps=tcfg.get("total_steps", 100000),
        shift=tcfg.get("shift", 3.0), cfg_dropout=tcfg.get("cfg_dropout", 0.1),
        out_dir=tcfg.get("out_dir", "out/run"), ckpt_every=tcfg.get("ckpt_every", 500),
        log_every=tcfg.get("log_every", 10), ema_sync_every=tcfg.get("ema_sync_every", 10),
        compile_dit=bool(tcfg.get("compile_dit", False)),
        force_flash_sdpa=bool(tcfg.get("force_flash_sdpa", False)),
    )
    resume = _resolve_resume(args, tr)
    if resume:
        print(f"[resume] loading {resume}", flush=True)
        tr.load(resume, load_ema=True)
    real_loop(cfg, tr, args)


if __name__ == "__main__":
    main()
