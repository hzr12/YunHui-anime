#!/usr/bin/env bash
# ==============================================================================
# YunHui-anime — end-to-end training launcher (single GPU, ROCm/CUDA)
#
# Default: configs/mixed_res.yaml — ONE weight trained on 256/512/1024 px
#          in the same stream (34/33/33%), plus 35% NL / 15% e621-in-NL.
#
# First run on the cloud machine:
#   export HF_ENDPOINT=https://hf-mirror.com
#   export MODELSCOPE_TOKEN=ms_xxx          # from modelscope.cn/my/myaccesstoken
#   export YH_CLOUD_REPO=<user>/YunHui-anime   # auto-created as private repo
#   ./run.sh --probe-only                   # hardware check
#   ./run.sh --steps 100                    # short run + verify cloud upload
#   ./run.sh                                # full training (resumes automatically)
#
# Options:
#   --config PATH      override config (default configs/mixed_res.yaml)
#   --resume MODE      auto | none | local ckpt dir (default auto)
#   --steps N          override train.total_steps (smoke test / short run)
#   --publish          export safetensors + Q4_K_M GGUF to ModelScope at end
#   --quants LIST      comma-separated GGUF quants for --publish (default q4_k_m)
#   --version V        export version tag (default 0.1)
#   --probe-only       check Python deps + GPU/bf16/SDPA/Muon, then exit
#   --smoke            CPU dummy-data smoke test, no downloads, no token
#   -h, --help         show this help
#
# Environment overrides:
#   ASSET_BACKEND=modelscope|hf   frozen weights source (default modelscope)
#   LIVE_INDEX=1 (default)   zero-disk concurrent index + streaming training
#   DATA_SOURCE=modelscope|hf   danbooru2026 endpoint (default modelscope)
#   INCLUDE_ESSENCE=1        35% natural-language captions (default 1)
#   NL_RATIO / NL_E621_RATIO   caption mixture (default 0.35 / 0.15)
#   SWANLAB_MODE=local|online|offline|disabled   (default local)
#   SHOW_INDEX_BAR=1         show separate parquet index progress bar
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/mixed_res.yaml"
RESUME="auto"
STEPS=""
PUBLISH=0
PROBE_ONLY=0
SMOKE=0
VERSION="0.1"
QUANTS=("q4_k_m")          # Q8_0 optional via --quants q4_k_m,q8_0

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export ASSET_BACKEND="${ASSET_BACKEND:-modelscope}"   # modelscope | hf (hf-mirror)
export LIVE_INDEX="${LIVE_INDEX:-1}"
export DATA_SOURCE="${DATA_SOURCE:-modelscope}"
export INCLUDE_ESSENCE="${INCLUDE_ESSENCE:-1}"
export NL_RATIO="${NL_RATIO:-0.35}"
export NL_E621_RATIO="${NL_E621_RATIO:-0.15}"
export SWANLAB_MODE="${SWANLAB_MODE:-local}"

# >>> 在此填入你的 ModelScope 凭证（也可在 shell 中先 export，优先级更高）<<<
export MODELSCOPE_TOKEN="${MODELSCOPE_TOKEN:-ms-}"
export YH_CLOUD_REPO="${YH_CLOUD_REPO:-}"

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() { printf '\033[1;36m[run]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[run] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)     CONFIG="$2"; shift 2 ;;
    --resume)     RESUME="$2"; shift 2 ;;
    --steps)      STEPS="$2"; shift 2 ;;
    --publish)    PUBLISH=1; shift ;;
    --quants)     IFS="," read -r -a QUANTS <<< "$2"; shift 2 ;;
    --version)    VERSION="$2"; shift 2 ;;
    --probe-only) PROBE_ONLY=1; shift ;;
    --smoke)      SMOKE=1; shift ;;
    -h|--help)    sed -n '2,34p' "$0"; exit 0 ;;
    *)            die "unknown argument: $1 (use --help)" ;;
  esac
done

[[ -f "$CONFIG" ]] || die "config not found: $CONFIG"

# ------------------------------------------------------------------------------
# Smoke: CPU, random tiny data, no downloads / no token
# ------------------------------------------------------------------------------
if [[ "$SMOKE" == "1" ]]; then
  log "CPU smoke test (dummy data, no downloads)"
  python scripts/train.py --config configs/smoke_dummy.yaml --smoke-dummy
  exit 0
fi

# ------------------------------------------------------------------------------
# 1. Environment & hardware (never touches torch/ROCm)
# ------------------------------------------------------------------------------
log "Python: $(python -V 2>&1)"
python tools/check_env.py || die "missing dependencies; see pip command above"
python -c "import torch; assert hasattr(torch.optim, 'Muon')" || die "torch>=2.10 with torch.optim.Muon required"

log "Probing GPU / bf16 / SDPA / Muon..."
python scripts/probe_env.py --skip-heavy || die "GPU probe failed"
if [[ "$PROBE_ONLY" == "1" ]]; then
  exit 0
fi

# ------------------------------------------------------------------------------
# 2. Cloud credentials (ModelScope repo is auto-created on first upload)
# ------------------------------------------------------------------------------
[[ -n "${MODELSCOPE_TOKEN:-}" && "${MODELSCOPE_TOKEN}" != "ms-" ]] || die "fill MODELSCOPE_TOKEN in run.sh or export a real token"
[[ -n "${YH_CLOUD_REPO:-}" ]] || die "fill YH_CLOUD_REPO in run.sh (e.g. <user>/YunHui-anime)"

# ------------------------------------------------------------------------------
# 3. Frozen base weights (~3.7 GB on disk; skipped if already present)
# ------------------------------------------------------------------------------
if [[ ! -f assets/spark/config.json || ! -f assets/qwen_image/vae/config.json ]]; then
  log "Fetching frozen Spark + Qwen-Image VAE via $ASSET_BACKEND (~3.7GB)"
  python tools/fetch_assets.py --out assets --backend "$ASSET_BACKEND"
else
  log "Frozen assets present in assets/ (skipping download)"
fi

# ------------------------------------------------------------------------------
# 4. Train (zero-disk live index concurrent with training; auto-resume)
# ------------------------------------------------------------------------------
TRAIN_ARGS=(--config "$CONFIG" --resume "$RESUME" --cloud-repo "$YH_CLOUD_REPO" --cloud-backend modelscope)
TMP_CFG=""
if [[ -n "$STEPS" ]]; then
  TMP_CFG="$(mktemp --suffix=.yaml)"
  python - "$CONFIG" "$STEPS" > "$TMP_CFG" <<'PY'
import sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
out = []
for ln in lines:
    if ln.lstrip().startswith("total_steps:"):
        indent = ln[:len(ln) - len(ln.lstrip())]
        out.append(f"{indent}total_steps: {sys.argv[2]}")
    else:
        out.append(ln)
print("\n".join(out))
PY
  TRAIN_ARGS=(--config "$TMP_CFG" --resume "$RESUME" --cloud-repo "$YH_CLOUD_REPO" --cloud-backend modelscope)
fi

log "Training | config=$CONFIG resume=$RESUME LIVE_INDEX=$LIVE_INDEX DATA_SOURCE=$DATA_SOURCE"
log "  NL_RATIO=$NL_RATIO NL_E621_RATIO=$NL_E621_RATIO SWANLAB_MODE=$SWANLAB_MODE"
cleanup() { [[ -n "$TMP_CFG" ]] && rm -f "$TMP_CFG"; }
trap cleanup EXIT
python scripts/train.py "${TRAIN_ARGS[@]}"
cleanup; TMP_CFG=""

# ------------------------------------------------------------------------------
# 5. Optional export + publish to ModelScope
# ------------------------------------------------------------------------------
if [[ "$PUBLISH" == "1" ]]; then
  OUT_DIR="$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1],encoding="utf-8"))["train"].get("out_dir","out/mixed_res"))' "$CONFIG")"
  LATEST="$(ls -d "$OUT_DIR"/ckpt-* 2>/dev/null | sort -V | tail -1)"
  [[ -n "$LATEST" ]] || die "no checkpoint found in $OUT_DIR"
  EXPORT_DIR="$OUT_DIR/exports/v${VERSION}"
  mkdir -p "$EXPORT_DIR"
  log "Exporting $LATEST -> $EXPORT_DIR"
  python tools/export_comfy.py --ckpt "$LATEST" --out "$EXPORT_DIR" --version "$VERSION"
  for Q in "${QUANTS[@]}"; do
    QNAME="$Q"; [[ "$Q" == "q4_k_m" ]] && QNAME="Q4_K_M"; [[ "$Q" == "q8_0" ]] && QNAME="Q8_0"
    python tools/export_gguf.py --ckpt "$LATEST" --out "$EXPORT_DIR/YunHui-anime-v${VERSION}-${QNAME}.gguf" --quant "$Q"
  done
  log "Publishing $EXPORT_DIR -> https://modelscope.cn/models/$YH_CLOUD_REPO"
  python tools/publish_modelscope.py --repo "$YH_CLOUD_REPO" --dir "$EXPORT_DIR"
fi

log "Done."
