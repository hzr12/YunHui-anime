"""YunHui-anime training entry (single GPU, upstream ROCm).

Usage (cloud, AMD W7900D):
    HF_ENDPOINT=https://hf-mirror.com HF_TOKEN=... python scripts/train.py --config configs/stage1_256.yaml
    python scripts/train.py --config ... --smoke-dummy     # no downloads, random tensors, CPU or GPU
    python scripts/train.py --config ... --resume out/stage1/ckpt-500

What it does:
  * builds YunHuiDiT + SparkTextAdapter (random init)
  * loads frozen Qwen-Image VAE and frozen Spark-X2.6-1.7B (safetensors, hf-mirror)
  * streams images/captions from hf-mirror (no full dataset download)
  * trains with Muon+AdamW, gradient checkpointing, EMA
  * saves checkpoints; if HZR_HUB_REPO is set, uploads them to a HF repo through HubStore
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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
    from yunhui_anime.testing import DummyVAE, DummySpark
    b = {"pixel_values": torch.randn(2, 3, 64, 64),
         "input_ids": torch.randint(0, 64, (2, gpt_like_tokens)),
         "attention_mask": torch.ones(2, gpt_like_tokens, dtype=torch.long)}
    for _ in range(steps):
        loss = trainer.fit_step([b])
        print(f"[smoke] step {trainer.step} loss {loss:.4f}")
    return trainer


def real_loop(cfg: dict, trainer, args):
    from yunhui_anime.data.streaming import StreamingTarShards
    from yunhui_anime.data.mixture import BucketMixtureStream
    from yunhui_anime.data.collate import Collator
    from yunhui_anime.train.checkpoint import verify_checkpoint

    xcfg = cfg.get("data", {})
    idx_dir = args.index_dir or xcfg.get("index_dir", "out/index")
    ds = BucketMixtureStream(idx_dir,
                             sfw_target=xcfg.get("sfw_target", 3_000_000),
                             nsfw_target=xcfg.get("nsfw_target", 2_500_000),
                             max_side=xcfg.get("max_side", 1024),
                             max_pixels=xcfg.get("max_pixels", 1024 * 1024),
                             seed=xcfg.get("seed", 0))
    coll = Collator(tokenizer=trainer.text_encoder.tokenizer,
                    max_length=xcfg.get("text_max_length", 64))
    it = iter(ds)
    grad_accum = trainer.grad_accum
    done = False
    while not done and trainer.step < trainer.total_steps:
        batches = []
        for _ in range(grad_accum):
            samples = []
            for _ in range(trainer.batch_size):
                try:
                    s = next(it)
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
        if trainer.step % trainer.eta_log_every == 0:
            print(f"[train] step {trainer.step}/{trainer.total_steps} loss {loss:.4f} "
                  f"lr {trainer.opt.lr_now:.3g}", flush=True)
        if trainer.ckpt_every and trainer.step % trainer.ckpt_every == 0:
            save_and_upload(cfg, trainer, args)
    return trainer


def save_and_upload(cfg, trainer, args):
    from yunhui_anime.train.checkpoint import HubStore, verify_checkpoint
    ckpt = Path(trainer.out_dir) / f"ckpt-{trainer.step}"
    meta = trainer.save()
    ok, bad = verify_checkpoint(ckpt)
    print(f"[ckpt] {ckpt} verify={ok} bad={bad[:3]}", flush=True)
    repo = args.hub_repo or os.environ.get("HZR_HUB_REPO")
    if repo and ok:
        try:
            store = HubStore(repo, repo_type="model", token=args.hf_token or os.environ.get("HF_TOKEN"))
            store.upload_folder(ckpt, f"ckpts/ckpt-{trainer.step}")
            store.upload_file(ckpt / "meta.json", f"ckpts/latest.json")
            print(f"[ckpt] uploaded to {repo}", flush=True)
        except Exception as e:
            print(f"[ckpt] upload failed: {type(e).__name__}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_256.yaml")
    ap.add_argument("--smoke-dummy", action="store_true", help="random tiny data, no weights")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--hub-repo", default=None)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--assets", default="assets")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tcfg = cfg.get("train", {})

    dit, adapter = build_model(cfg)

    if args.smoke_dummy:
        from yunhui_anime.testing import DummyVAE, DummySpark
        from yunhui_anime.train.trainer import YunHuiTrainer
        tr = YunHuiTrainer(dit, adapter, DummyVAE(), DummySpark(64), device="cpu",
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
    spark = SparkHFBackend(device=device, dtype=torch.bfloat16,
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
    )
    if args.resume:
        tr.load(args.resume)
    real_loop(cfg, tr, args)


if __name__ == "__main__":
    main()
