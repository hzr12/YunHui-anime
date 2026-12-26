#!/usr/bin/env bash
# ==============================================================================
# YunHui-anime — End-to-end training runner (single GPU, ROCm/CUDA)
#
# Usage:
#   chmod +x run.sh
#   export MODELSCOPE_TOKEN=ms_xxx          # required ONLY for cloud ckpt/publish
#   export YH_CLOUD_REPO=<user>/YunHui-anime
#   ./run.sh                                # full pipeline
#   ./run.sh --probe-only                   # environment probe only
#   ./run.sh --smoke                        # CPU smoke test (no downloads)
#   ./run.sh --resume auto                  # resume from latest ModelScope ckpt
#   ./run.sh --config configs/stage1_256.yaml --steps 5000 --publish
#
# Environment switches:
#   LIVE_INDEX=1        zero-disk concurrent index + training (default 1)
#   DATA_SOURCE=hf|modelscope   danbooru2026 endpoint for LIVE_INDEX (default modelscope)
#   INCLUDE_ESSENCE=1   35% NL / 15% e621-in-NL (default 1)
#   NL_RATIO / NL_E621_RATIO   override mixing ratios
#   SWANLAB_MODE=local|online|disabled|offline
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/stage1_256.yaml"
RESUME="auto"
STEPS=""
PUBLISH=0
PROBE_ONLY=0
SMOKE=0
STAGES=0
VERSION="0.1"
QUANTS=("q4_k_m")          # default: Q4_K_M only; add q8_0 via --quants q4_k_m,q8_0

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export LIVE_INDEX="${LIVE_INDEX:-1}"
export DATA_SOURCE="${DATA_SOURCE:-modelscope}"
export INCLUDE_ESSENCE="${INCLUDE_ESSENCE:-1}"
export NL_RATIO="${NL_RATIO:-0.35}"
export NL_E621_RATIO="${NL_E621_RATIO:-0.15}"
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

log() { echo -e "\033[1;36m[run.sh]\033[0m $*"; }
die() { echo -e "\033[1;31m[run.sh] ERROR:\033[0m $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)     CONFIG="$2"; shift 2 ;;
    --resume)     RESUME="$2"; shift 2 ;;
    --steps)      STEPS="$2"; shift 2 ;;
    --publish)    PUBLISH=1; shift ;;
    --stages)     STAGES=1; shift ;;    # single-weight curriculum 256 -> 512 -> 1024
    --mixed)      CONFIG="configs/mixed_res.yaml"; shift ;;  # mix 256/512/1024 in same stream
    --probe-only) PROBE_ONLY=1; shift ;;
    --smoke)      SMOKE=1; shift ;;
    --version)    VERSION="$2"; shift 2 ;;
    --quants)     IFS="," read -r -a QUANTS <<< "$2"; shift 2 ;;   # e.g. --quants q4_k_m,q8_0
    -h|--help)    sed -n '2,30p' "$0"; exit 0 ;;
    *)            die "unknown argument: $1 (use --help)" ;;
  esac
done

[[ -f "$CONFIG" ]] || die "config not found: $CONFIG"

# ------------------------------------------------------------------------------
# 0. Smoke mode: no downloads, CPU only
# ------------------------------------------------------------------------------
if [[ "$SMOKE" == "1" ]]; then
  log "CPU smoke test (dummy data, no downloads)"
  python scripts/train.py --config configs/smoke_dummy.yaml --smoke-dummy
  exit 0
fi

# ------------------------------------------------------------------------------
# 1. Python & deps check (never touches torch / ROCm)
# ------------------------------------------------------------------------------
log "Python: $(python -V 2>&1)"
python tools/check_env.py || die "environment check failed; install missing packages from requirements.txt"
python -c "import torch; assert hasattr(torch.optim,'Muon'), 'torch.optim.Muon missing'" || die "torch>=2.9 with Muon required (cloud image has 2.12+rocm7.14.1)"

# ------------------------------------------------------------------------------
# 2. Hardware probe (optional stop)
# ------------------------------------------------------------------------------
log "Probing GPU / SDPA / Muon / bf16..."
python scripts/probe_env.py --skip-heavy || die "GPU probe failed"
if [[ "$PROBE_ONLY" == "1" ]]; then
  log "probe-only requested; exiting"
  exit 0
fi

# ------------------------------------------------------------------------------
# 3. Fetch frozen Spark text encoder + Qwen-Image VAE (hf-mirror, ~3.7GB)
# ------------------------------------------------------------------------------
if [[ ! -f assets/spark/config.json || ! -f assets/qwen_image/vae/config.json ]]; then
  log "Fetching frozen Spark-X2.6-1.7B and Qwen-Image VAE from $HF_ENDPOINT"
  python tools/fetch_assets.py --out assets --endpoint "$HF_ENDPOINT"
else
  log "Frozen assets already present in assets/ (skipping download)"
fi

# ------------------------------------------------------------------------------
# 4. Cloud credentials (ModelScope only; no HF token needed)
# ------------------------------------------------------------------------------
if [[ -n "${MODELSCOPE_TOKEN:-}" ]]; then
  log "ModelScope cloud checkpointing enabled: ${YH_CLOUD_REPO:-<unset>}"
else
  log "MODELSCOPE_TOKEN not set -> local checkpoints only"
fi

# ------------------------------------------------------------------------------
# 5. Train (zero-disk live index concurrent with training)
# ------------------------------------------------------------------------------
TRAIN_ARGS=(--config "$CONFIG" --resume "$RESUME")
if [[ -n "$STEPS" ]]; then
  TMP_CFG="$(mktemp --suffix=.yaml)"
  sed -E "s/^([[:space:]]*)total_steps:.*/\1total_steps: $STEPS/" "$CONFIG" > "$TMP_CFG"
  TRAIN_ARGS=(--config "$TMP_CFG" --resume "$RESUME")
fi

log "Starting training | LIVE_INDEX=$LIVE_INDEX DATA_SOURCE=$DATA_SOURCE "
log "  NL_RATIO=$NL_RATIO NL_E621_RATIO=$NL_E621_RATIO SWANLAB_MODE=$SWANLAB_MODE"
if [[ "$STAGES" == "1" ]]; then
  # One continuous weight line: each stage resumes from previous stage's checkpoint
  # (model + Muon momentum + AdamW + EMA + step/RNG), ONLY max_side/max_pixels change.
  for STAGE_CFG in configs/stage1_256.yaml configs/stage2_512.yaml configs/stage3_1024.yaml; do
    log "Single-weight curriculum stage: $STAGE_CFG (--resume auto)"
    python scripts/train.py --config "$STAGE_CFG" --resume auto
  done
else
  python scripts/train.py "${TRAIN_ARGS[@]}"
fi
[[ -n "${STEPS:-}" ]] && rm -f "$TMP_CFG"

# ------------------------------------------------------------------------------
# 6. Export + publish to ModelScope (optional)
# ------------------------------------------------------------------------------
if [[ "$PUBLISH" == "1" ]]; then
  [[ -n "${MODELSCOPE_TOKEN:-}" ]] || die "--publish requires MODELSCOPE_TOKEN"
  LATEST="$(ls -d out/*/ckpt-* 2>/dev/null | sort -V | tail -1)"
  [[ -n "$LATEST" ]] || die "no checkpoint found under out/ for export"
  EXPORT_DIR="out/exports/v${VERSION}"
  mkdir -p "$EXPORT_DIR"
  log "Exporting $LATEST -> $EXPORT_DIR (safetensors + Q4_K_M GGUF; Q8_0 optional)"
  python tools/export_comfy.py --ckpt "$LATEST" --out "$EXPORT_DIR" --version "$VERSION"
  for Q in "${QUANTS[@]}"; do
    QNAME="$Q"; [[ "$Q" == "q4_k_m" ]] && QNAME="Q4_K_M"
    [[ "$Q" == "q8_0" ]] && QNAME="Q8_0"
    python tools/export_gguf.py --ckpt "$LATEST" \
        --out "$EXPORT_DIR/YunHui-anime-v${VERSION}-${QNAME}.gguf" --quant "$Q"
  done
  [[ -n "${YH_CLOUD_REPO:-}" ]] || die "--publish requires YH_CLOUD_REPO=<user>/YunHui-anime"
  log "Publishing to ModelScope: https://modelscope.cn/models/${YH_CLOUD_REPO}"
  python tools/publish_modelscope.py --repo "$YH_CLOUD_REPO" --dir "$EXPORT_DIR"
fi

log "Done."
