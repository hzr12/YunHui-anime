# YunHui-anime

A from-scratch anime text-to-image and image-to-image diffusion model.

YunHui-anime pairs frozen pretrained encoders with a randomly initialised diffusion
transformer that is trained end to end.

## Architecture

| Component | Role | State |
|---|---|---|
| Spark-X2.6-1.7B | text encoder (last hidden states, 2048-d) | frozen |
| Qwen-Image VAE | 16-channel latent codec, 8× spatial downscale | frozen |
| SparkTextAdapter | two-layer transformer, 2048 → 1536, ~91M | trained |
| YunHuiDiT | 30-layer transformer, 1536-d, 24 heads, SwiGLU, 2D RoPE, AdaLN-Zero, cross-attention, ~1.51B | trained |

Total trainable parameters: **1.60B**. The denoiser is trained with rectified-flow
(flow matching) in the 16-channel latent space, optimised with **Muon** for 2D hidden
weights plus **AdamW** for 1D parameters, and an exponential moving average is kept
for evaluation.

- Text-to-image: Euler integration from pure noise.
- Image-to-image: SDEdit-style start from a noised source latent (strength 0–1),
  using the same weights — no paired dataset is required.

## Repository layout

```
src/yunhui_anime/
  models/      dit.py, text_adapter.py, vae.py
  train/       flow_loss.py, optim.py, trainer.py, checkpoint.py, ema.py
  text/        spark_hf.py (safetensors backend + compatibility shim)
  data/        registry.py, index.py, streaming.py, mixture.py, captions.py, collate.py
  pipelines/   sampler.py (text-to-image / image-to-image)
scripts/       train.py, probe_env.py
tools/         count_params.py, check_env.py, fetch_assets.py, memory_budget.py
configs/       training configurations
tests/         CPU smoke tests
```

## Single-weight progressive resolution

One checkpoint line trains 256px -> 512px -> 1024px without reinitializing:

```bash
./run.sh --stages --publish
```

Stages share the exact same DiT + adapter + Muon momentum + AdamW + EMA + step counter:
`configs/stage1_256.yaml` (100k steps) -> `configs/stage2_512.yaml` (60k) ->
`configs/stage3_1024.yaml` (30k).  Only `max_side` / `max_pixels` / `grad_accum`
change; the architecture is resolution-agnostic (2D RoPE, 2x2 patchify, no absolute
position embeddings).  `--resume auto` restores full optimizer/EMA state from ModelScope.

## Mixed-resolution training (one weight, all sizes at once)

`./run.sh --mixed` trains with `configs/mixed_res.yaml`: each sample is drawn at
256 / 512 / 1024 (34/33/33%) inside the **same** stream, alongside the 35% NL /
15% e621 caption mix.  Collator pads each batch to its max (H,W) and produces a
`pixel_mask` so padded latent patches are excluded from the flow-matching loss.
This works because DiT is resolution-agnostic (2D RoPE, 2x2 patchify, no absolute
position embeddings) and all sizes are multiples of 16 (8x VAE * 2x patch).

## End-to-end runner (Linux cloud, ROCm)

`run.sh` defaults to `configs/mixed_res.yaml`: one weight trained on 256/512/1024 px
in the same stream (34/33/33%), with 35% NL / 15% e621-in-NL captions and zero-disk
live indexing (`LIVE_INDEX=1`, `DATA_SOURCE=modelscope`, `ASSET_BACKEND=modelscope`). Frozen Spark + Qwen-Image VAE also download from ModelScope by default (`ASSET_BACKEND=hf` switches to hf-mirror).

```bash
export HF_ENDPOINT=https://hf-mirror.com
export MODELSCOPE_TOKEN=ms_xxx
export YH_CLOUD_REPO=<user>/YunHui-anime   # auto-created as a private repo on first upload
./run.sh --probe-only                  # hardware check
./run.sh --steps 100                   # short run; verify cloud checkpoint upload
./run.sh                               # full training (--resume auto by default)
./run.sh --publish                     # at end: export safetensors + Q4_K_M GGUF to ModelScope
./run.sh --publish --quants q4_k_m,q8_0  # include optional Q8_0
```

## Quick checks

```bash
python tools/count_params.py
PYTHONPATH=src python -m pytest tests -q
python scripts/train.py --config configs/smoke_dummy.yaml --smoke-dummy
```

The smoke path uses tiny randomly initialised models and dummy tensors; it needs no
downloads and runs on CPU.

## Training

1. Prepare the Python environment (`requirements.txt`).
2. Download the base assets (`tools/fetch_assets.py`): Spark text encoder and the
   Qwen-Image VAE.
3. Build the sample index from the official dataset metadata
   (`yunhui_anime.data.index.build_index`).
4. Start training:

```bash
python scripts/train.py --config configs/stage1_256.yaml
```

Training images and captions are streamed on demand; the datasets are never fully
downloaded.  Checkpoints contain model weights, optimizer momentum, EMA and trainer
state, with SHA-256 verification and atomic replacement.

## Captions

Captions are derived from the source tags, with a content-class prefix.

## Status

Model core, trainer, checkpointing, streaming data pipeline and sampling are
implemented and covered by CPU smoke tests.  Production training, export and
ComfyUI integration are follow-up work; nothing here has been trained on real
image data yet.

## ComfyUI

A custom node pack lives in [`comfy/ComfyUI-YunHui-anime/`](comfy/ComfyUI-YunHui-anime/).
Copy it into `ComfyUI/custom_nodes/` and place the exported single-file model
(`tools/export_comfy.py`) into `ComfyUI/models/diffusion_models/`.  Nodes:

- `YunHuiAnimeLoader` → MODEL (safetensors single file)
- `YunHuiAnimeLoaderGGUF` → MODEL (GGUF single file, Q8_0/F16; integrates with
  city96's ComfyUI-GGUF lazy dequant when installed)
- `YunHuiAnimeSparkEncode` → CONDITIONING (Spark text encoder, safetensors|gguf)
- `YunHuiAnimeFlowSampler` → LATENT (flow-matching Euler; `strength<1` + input latent = image-to-image)

Ready-made graphs: `workflows/t2i.json` and `workflows/i2i.json` (standard ComfyUI
`VAELoader`/`VAEDecode` with the Qwen-Image VAE).

### Experiment tracking (SwanLab, optional)

`swanlab` is enabled by default in local mode (no account needed) and logs
`train/loss`, `train/lr_muon`, `train/lr_adamw`, `train/step_time_s` plus config.
To disable: `export SWANLAB_MODE=disabled`.  To push to SwanLab cloud:
`swanlab login` (or `SWANLAB_API_KEY=...`) and `export SWANLAB_MODE=online`.

### ModelScope publishing

Exported model files (safetensors / gguf / json) can be published directly to a
ModelScope model repo (the default cloud target):

```bash
export MODELSCOPE_TOKEN=ms_xxx       # from https://modelscope.cn/my/myaccesstoken
python tools/export_comfy.py --ckpt out/run/ckpt-1000 --out out/exports/v0.1 --version 0.1
python tools/export_gguf.py --ckpt out/run/ckpt-1000 --out out/exports/v0.1/YunHui-anime-v0.1-Q4_K_M.gguf --quant q4_k_m
python tools/publish_modelscope.py --repo <user>/YunHui-anime --dir out/exports/v0.1
```

Checkpoints are also auto-saved to ModelScope during training (set
`YH_CLOUD_REPO=<user>/YunHui-anime` and `MODELSCOPE_TOKEN`);
`--resume auto` pulls the latest verified checkpoint from there.

### GGUF export

```bash
python tools/export_gguf.py --ckpt out/run/ckpt-1000 --out YunHui-anime-v0.1-Q8_0.gguf --quant q8_0
```

Standard GGUF v3 (verified with `gguf-py`'s reader); config travels in GGUF metadata
so the file is self-contained.  Q8_0 is quality-gated (forward rel-err 0.67% vs bf16
on test models); f16 is near-lossless; no Q4 quality claims.
