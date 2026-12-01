#!/usr/bin/env bash
# Download benchmark metric checkpoints into WORLDATLAS_CHECKPOINT_ROOT (default: ckpt/).
#
# Usage:
#   bash scripts/download_metric_checkpoints.sh                        # core metric weights
#   bash scripts/download_metric_checkpoints.sh --hf-cache             # core + HF/Torch caches
#   bash scripts/download_metric_checkpoints.sh --suite image_static   # full offline set for image_static
#   bash scripts/download_metric_checkpoints.sh --suite image_dynamic  # full offline set for image_dynamic
#   bash scripts/download_metric_checkpoints.sh --suite memory_loop    # full offline set for memory_loop (30s & 60s)
#   bash scripts/download_metric_checkpoints.sh --all                  # everything for all 3 suites
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${WORLDATLAS_CHECKPOINT_ROOT:-$ROOT/ckpt}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: python or python3 not found in PATH" >&2
  exit 1
fi

export CKPT
export HF_HOME="$CKPT/huggingface"
export HF_HUB_CACHE="$CKPT/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="$CKPT/huggingface/hub"
export TRANSFORMERS_CACHE="$CKPT/huggingface/hub"
export TORCH_HOME="$CKPT/torch"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

DOWNLOAD_HF_CACHE=0
DOWNLOAD_ALL=0
FORCE_DOWNLOAD=0
DRY_RUN=0
SUITE_MODE=0
NEED_IMAGE_STATIC=0
NEED_IMAGE_DYNAMIC=0
NEED_MEMORY_LOOP=0

TMP_FILES=()
cleanup_tmp() {
  local f
  for f in "${TMP_FILES[@]:-}"; do
    if [[ -n "$f" ]]; then
      rm -f "$f"
    fi
  done
}
trap cleanup_tmp EXIT

usage() {
  cat <<EOF
Usage: bash scripts/download_metric_checkpoints.sh [OPTIONS]

Options:
  --suite SUITE   Download the complete offline weight set (including HF/Torch caches)
                  for one or more suites: image_static, image_dynamic, memory_loop.
                  Repeatable or comma-separated (e.g. --suite image_static,memory_loop).
  --hf-cache      Preload Hugging Face / Torch caches used by CLIP, DINOv2, DA3, MEt3R, etc.
  --all           Download everything for all suites (image_static, image_dynamic, memory_loop)
  --force         Re-download files even if already present and non-empty
  --dry-run       Print planned downloads without modifying files or contacting the network
  -h, --help      Show this help message

Default (no --suite / --all):
  Downloads core bundled and official metric weights (without HPSv3, JEDi/FVMD/TRAJAN,
  ViPE memory extras, TransNetV2, or HF/Torch caches).

Environment:
  WORLDATLAS_CHECKPOINT_ROOT   Checkpoint root (default: \$REPO/ckpt)
  PYTHON_BIN                   Python interpreter to use (default: python or python3)
EOF
}

register_suite() {
  local raw="$1"
  local IFS=','
  local token
  for token in $raw; do
    case "$token" in
      image_static) NEED_IMAGE_STATIC=1; SUITE_MODE=1 ;;
      image_dynamic) NEED_IMAGE_DYNAMIC=1; SUITE_MODE=1 ;;
      memory_loop) NEED_MEMORY_LOOP=1; SUITE_MODE=1 ;;
      "") ;;
      *)
        echo "Unknown suite: $token (expected image_static, image_dynamic, or memory_loop)" >&2
        usage
        exit 1
        ;;
    esac
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      if [[ $# -lt 2 ]]; then
        echo "Error: --suite requires a value" >&2
        usage
        exit 1
      fi
      register_suite "$2"
      shift 2
      ;;
    --suite=*)
      register_suite "${1#--suite=}"
      shift
      ;;
    --hf-cache)
      DOWNLOAD_HF_CACHE=1
      shift
      ;;
    --all)
      DOWNLOAD_ALL=1
      DOWNLOAD_HF_CACHE=1
      NEED_IMAGE_STATIC=1
      NEED_IMAGE_DYNAMIC=1
      NEED_MEMORY_LOOP=1
      shift
      ;;
    --force)
      FORCE_DOWNLOAD=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

# Legacy default (no --suite and no --all) downloads core + official weights across suites.
LEGACY_CORE_MODE=0
if [[ "$SUITE_MODE" == "0" && "$DOWNLOAD_ALL" == "0" ]]; then
  LEGACY_CORE_MODE=1
fi

HF_HUB_ENSURED=0
GDOWN_ENSURED=0

ensure_hf_hub() {
  if [[ "$HF_HUB_ENSURED" == "1" ]]; then
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] ensure huggingface_hub in $PYTHON_BIN"
    HF_HUB_ENSURED=1
    return 0
  fi
  if ! "$PYTHON_BIN" -c "import huggingface_hub" >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install -q huggingface_hub
  fi
  HF_HUB_ENSURED=1
}

ensure_gdown() {
  if [[ "$GDOWN_ENSURED" == "1" ]]; then
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] ensure gdown in $PYTHON_BIN"
    GDOWN_ENSURED=1
    return 0
  fi
  if ! command -v gdown >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install -q gdown
  fi
  GDOWN_ENSURED=1
}

download_file() {
  local dest="$1"
  local url="$2"
  if [[ "$FORCE_DOWNLOAD" == "0" && -s "$dest" ]]; then
    echo "  [skip] already present: $dest"
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] wget $url -> $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  local tmp="${dest}.tmp.$$"
  TMP_FILES+=("$tmp")
  wget -q -O "$tmp" "$url"
  if [[ ! -s "$tmp" ]]; then
    echo "Error: downloaded empty file from $url" >&2
    rm -f "$tmp"
    return 1
  fi
  mv -f "$tmp" "$dest"
}

copy_file() {
  local src="$1"
  local dest="$2"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] cp $src -> $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  cp -f "$src" "$dest"
}

download_hf_file() {
  local repo_id="$1"
  local filename="$2"
  local dest="$3"
  if [[ "$FORCE_DOWNLOAD" == "0" && -s "$dest" ]]; then
    echo "  [skip] already present: $dest"
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] hf_hub_download $repo_id/$filename -> $dest"
    return 0
  fi
  ensure_hf_hub
  mkdir -p "$(dirname "$dest")"
  "$PYTHON_BIN" - "$repo_id" "$filename" "$dest" <<'PY'
import shutil
import sys
from huggingface_hub import hf_hub_download

repo_id, filename, dest = sys.argv[1:4]
src = hf_hub_download(repo_id=repo_id, filename=filename)
shutil.copy2(src, dest)
print(f"  [ok] {dest}")
PY
}

download_hf_snapshot() {
  local repo_id="$1"
  local local_dir="${2:-}"
  local revision="${3:-}"
  if [[ "$DRY_RUN" == "1" ]]; then
    local extra=""
    [[ -n "$revision" ]] && extra+=" --revision $revision"
    [[ -n "$local_dir" ]] && extra+=" --local-dir $local_dir"
    echo "  [dry-run] hf snapshot $repo_id$extra"
    return 0
  fi
  ensure_hf_hub
  if command -v huggingface-cli >/dev/null 2>&1; then
    local cmd=(huggingface-cli download "$repo_id")
    [[ -n "$revision" ]] && cmd+=(--revision "$revision")
    [[ -n "$local_dir" ]] && cmd+=(--local-dir "$local_dir")
    "${cmd[@]}"
  else
    "$PYTHON_BIN" - "$repo_id" "$local_dir" "$revision" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir, revision = sys.argv[1:4]
kwargs = {"repo_id": repo_id}
if local_dir:
    kwargs["local_dir"] = local_dir
if revision:
    kwargs["revision"] = revision
path = snapshot_download(**kwargs)
print(f"  [ok] {path}")
PY
  fi
}

download_droid_weights() {
  local dest="$CKPT/official_metrics/droid.pth"
  if [[ "$FORCE_DOWNLOAD" == "0" && -s "$dest" ]]; then
    echo "  [skip] already present: $dest"
    return 0
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] gdown droid.pth -> $dest"
    return 0
  fi
  ensure_gdown
  mkdir -p "$(dirname "$dest")"
  local tmp_droid="${dest}.tmp.$$"
  TMP_FILES+=("$tmp_droid")
  gdown 1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh -O "$tmp_droid"
  if [[ ! -s "$tmp_droid" ]]; then
    echo "Error: downloaded empty droid.pth" >&2
    rm -f "$tmp_droid"
    return 1
  fi
  mv -f "$tmp_droid" "$dest"
}

checkout_pinned_sources() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] $PYTHON_BIN scripts/checkout_dependencies.py $*"
    return 0
  fi
  "$PYTHON_BIN" "$ROOT/scripts/checkout_dependencies.py" "$@"
}

if [[ "$DRY_RUN" == "0" ]]; then
  mkdir -p "$CKPT"/{Video-Depth-Anything-Small,Prior-Depth-Anything,vipe,amt_model,raft_model/models,Pulse-of-Motion,musiq,official_metrics/models,HPSv3,JEDi,TRAJAN,TransNetV2,huggingface/hub,torch/hub/checkpoints,torch/hub/clip,torch/hub/pyiqa}
fi

# ---------------------------------------------------------------------------
# Feature flags derived from mode (--suite vs --all vs legacy default)
# ---------------------------------------------------------------------------
NEED_SHARED_QUALITY=0
NEED_CLIP_IQA=0
NEED_HPSV3=0
NEED_CLIP_B16=0
NEED_CLIP_B32=0
NEED_SEA_RAFT=0
NEED_DROID=0
NEED_MEGASAM=0
NEED_DA3=0
NEED_MET3R=0
NEED_JEDI=0
NEED_FVMD=0
NEED_TRAJAN=0
NEED_MOTION_ACC=0
NEED_MOTION_SMOOTH=0
NEED_PULSE=0
NEED_LONG_SEQ=0
NEED_VIPE_MEMORY=0
NEED_DINOV2=0
NEED_TRANSNET=0
NEED_LEGACY_DAV2_HF=0

if [[ "$LEGACY_CORE_MODE" == "1" ]]; then
  NEED_SHARED_QUALITY=1
  NEED_CLIP_IQA=1
  NEED_SEA_RAFT=1
  NEED_DROID=1
  NEED_MEGASAM=1
  NEED_MOTION_ACC=1
  NEED_MOTION_SMOOTH=1
  NEED_PULSE=1
  NEED_LONG_SEQ=1
fi

if [[ "$NEED_IMAGE_STATIC" == "1" ]]; then
  NEED_SHARED_QUALITY=1
  NEED_CLIP_IQA=1
  NEED_HPSV3=1
  NEED_CLIP_B16=1
  NEED_CLIP_B32=1
  NEED_SEA_RAFT=1
  NEED_DROID=1
  NEED_MEGASAM=1
  NEED_DA3=1
  NEED_MET3R=1
  NEED_JEDI=1
fi

if [[ "$NEED_IMAGE_DYNAMIC" == "1" ]]; then
  NEED_SHARED_QUALITY=1
  NEED_CLIP_IQA=1
  NEED_HPSV3=1
  NEED_CLIP_B16=1
  NEED_SEA_RAFT=1
  NEED_JEDI=1
  NEED_FVMD=1
  NEED_TRAJAN=1
  NEED_MOTION_ACC=1
  NEED_MOTION_SMOOTH=1
  NEED_PULSE=1
fi

if [[ "$NEED_MEMORY_LOOP" == "1" ]]; then
  NEED_SHARED_QUALITY=1
  NEED_DROID=1
  NEED_LONG_SEQ=1
  NEED_VIPE_MEMORY=1
  NEED_DINOV2=1
  NEED_TRANSNET=1
fi

if [[ "$DOWNLOAD_HF_CACHE" == "1" ]]; then
  NEED_CLIP_B16=1
  NEED_CLIP_B32=1
  NEED_DINOV2=1
  NEED_DA3=1
  NEED_MET3R=1
  NEED_LEGACY_DAV2_HF=1
fi

# ---------------------------------------------------------------------------
# [1/7] Shared quality / style / pyiqa offline weights
# ---------------------------------------------------------------------------
if [[ "$NEED_SHARED_QUALITY" == "1" ]]; then
  echo "[1/7] Shared quality / style / pyiqa weights (MUSIQ / VGG19 / LAION-Aes / CLIP-IQA+)..."

  download_file "$CKPT/musiq/musiq_spaq_ckpt-358bb6af.pth" \
    https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth

  download_file "$CKPT/torch/hub/checkpoints/vgg19-dcbb9e9d.pth" \
    https://download.pytorch.org/models/vgg19-dcbb9e9d.pth

  # LAION-Aesthetics (used by perceptual_quality, long_sequence_aesthetic_quality, rollout_aesthetic_drift)
  download_file "$CKPT/official_metrics/sac+logos+ava1-l14-linearMSE.pth" \
    https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth
  copy_file \
    "$CKPT/official_metrics/sac+logos+ava1-l14-linearMSE.pth" \
    "$CKPT/torch/hub/pyiqa/sac+logos+ava1-l14-linearMSE.pth"

  download_file "$CKPT/torch/hub/clip/ViT-L-14.pt" \
    https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt

  if [[ "$NEED_CLIP_IQA" == "1" ]]; then
    # CLIP-IQA+ (used by perceptual_quality in image_static and image_dynamic)
    download_file "$CKPT/torch/hub/clip/RN50.pt" \
      https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt

    download_file "$CKPT/torch/hub/pyiqa/CLIP-IQA+_learned_prompts-603f3273.pth" \
      https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/CLIP-IQA%2B_learned_prompts-603f3273.pth
  fi
fi

# ---------------------------------------------------------------------------
# [2/7] Official optical flow / SLAM / MegaSAM / SAM2 / VFIMamba / Pulse weights
# ---------------------------------------------------------------------------
echo "[2/7] Official metric runtime weights..."

if [[ "$NEED_SEA_RAFT" == "1" ]]; then
  download_hf_file \
    "Yarimasune/SEA-RAFT" \
    "Tartan-C-T-TSKH-spring540x960-M.pth" \
    "$CKPT/official_metrics/Tartan-C-T-TSKH-spring540x960-M.pth"
fi

if [[ "$NEED_DROID" == "1" ]]; then
  download_droid_weights
fi

if [[ "$NEED_MEGASAM" == "1" ]]; then
  checkout_pinned_sources mega-sam
  download_file "$ROOT/thirdparty/mega-sam/Depth-Anything/checkpoints/depth_anything_vitl14.pth" \
    https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth
  # MegaSAM requires the June 2024 UniDepthV2 snapshot (1d0d3c52).
  download_hf_snapshot "lpiccinelli/unidepth-v2-vitl14" "" "1d0d3c52f60b5164629d279bb9a7546458e6dcc4"
fi

if [[ "$NEED_MOTION_ACC" == "1" ]]; then
  download_file "$CKPT/official_metrics/groundingdino_swint_ogc.pth" \
    https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

  download_file "$CKPT/official_metrics/sam_vit_h_4b8939.pth" \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

  download_file "$CKPT/official_metrics/sam2.1_hiera_base_plus.pt" \
    https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt

  download_hf_snapshot "google-bert/bert-base-uncased" "$CKPT/official_metrics/bert-base-uncased"
fi

if [[ "$NEED_MOTION_SMOOTH" == "1" ]]; then
  download_hf_file "MCG-NJU/VFIMamba" "model.pkl" "$CKPT/official_metrics/VFIMamba.pkl"
  download_file "$CKPT/official_metrics/alexnet-owt-7be5be79.pth" \
    https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
fi

if [[ "$NEED_PULSE" == "1" ]]; then
  download_hf_file \
    "xiangbog/Visual_Chronometer" \
    "vc_common_10_60fps.ckpt" \
    "$CKPT/Pulse-of-Motion/vc_common_10_60fps.ckpt"
fi

if [[ "$NEED_LONG_SEQ" == "1" ]]; then
  download_file "$CKPT/Video-Depth-Anything-Small/video_depth_anything_vits.pth" \
    https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth

  download_file "$CKPT/amt_model/amt-s.pth" \
    https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth

  if [[ "$FORCE_DOWNLOAD" == "1" || ! -s "$CKPT/raft_model/models/raft-things.pth" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "  [dry-run] wget & unzip raft models.zip -> $CKPT/raft_model/models/raft-things.pth"
    else
      tmp_zip="$(mktemp /tmp/raft-models.XXXXXX.zip)"
      TMP_FILES+=("$tmp_zip")
      wget -q -O "$tmp_zip" https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip
      unzip -o "$tmp_zip" -d "$CKPT/raft_model"
      rm -f "$tmp_zip"
    fi
  else
    echo "  [skip] already present: $CKPT/raft_model/models/raft-things.pth"
  fi
  copy_file \
    "$CKPT/raft_model/models/raft-things.pth" \
    "$CKPT/official_metrics/models/raft-things.pth"
fi

# ---------------------------------------------------------------------------
# [3/7] HPSv3 + Qwen2-VL-7B-Instruct (image_static, image_dynamic)
# ---------------------------------------------------------------------------
if [[ "$NEED_HPSV3" == "1" ]]; then
  echo "[3/7] HPSv3 + Qwen2-VL-7B-Instruct (hpsv3_norm)..."
  checkout_pinned_sources HPSv3

  download_file "$CKPT/HPSv3/HPSv3.safetensors" \
    https://huggingface.co/MizzenAI/HPSv3/resolve/main/HPSv3.safetensors

  if [[ "$DRY_RUN" == "0" ]]; then
    "$PYTHON_BIN" - <<'PY'
from pathlib import Path
import json, os, struct

path = Path(os.environ["CKPT"]) / "HPSv3" / "HPSv3.safetensors"
size = path.stat().st_size
with path.open("rb") as handle:
    header_len = struct.unpack("<Q", handle.read(8))[0]
    metadata = json.loads(handle.read(header_len))
max_end = max(int(value["data_offsets"][1]) for value in metadata.values() if "data_offsets" in value)
covered = 8 + header_len + max_end
if size < covered:
    raise SystemExit(f"HPSv3 checkpoint truncated: {path} has {size} bytes, metadata covers {covered}")
if size > covered:
    print(f"truncating extra {size - covered} trailing bytes from {path}")
    os.truncate(path, covered)
PY
  else
    echo "  [dry-run] verify/trim safetensors header bounds on $CKPT/HPSv3/HPSv3.safetensors"
  fi

  if [[ -s "$ROOT/thirdparty/HPSv3/hpsv3/config/HPSv3_7B.yaml" && ( "$FORCE_DOWNLOAD" == "1" || ! -s "$CKPT/HPSv3/HPSv3_7B_local.yaml" ) ]]; then
    copy_file "$ROOT/thirdparty/HPSv3/hpsv3/config/HPSv3_7B.yaml" "$CKPT/HPSv3/HPSv3_7B_local.yaml"
  else
    download_file "$CKPT/HPSv3/HPSv3_7B_local.yaml" \
      https://raw.githubusercontent.com/MizzenAI/HPSv3/bd0c5fcb5f587617b0169c07222ab78d01e2f3c2/hpsv3/config/HPSv3_7B.yaml
  fi

  download_hf_snapshot "Qwen/Qwen2-VL-7B-Instruct" "$CKPT/Qwen2-VL-7B-Instruct"
else
  echo "[3/7] Skipping HPSv3 (pass --suite image_static|image_dynamic or --all to include)."
fi

# ---------------------------------------------------------------------------
# [4/7] Distribution & trajectory metrics (JEDi / FVMD / TRAJAN)
# ---------------------------------------------------------------------------
if [[ "$NEED_JEDI" == "1" || "$NEED_FVMD" == "1" || "$NEED_TRAJAN" == "1" ]]; then
  echo "[4/7] Distribution & trajectory weights (JEDi / FVMD / TRAJAN)..."
  dist_sources=()
  [[ "$NEED_FVMD" == "1" ]] && dist_sources+=(FVMD-frechet-video-motion-distance)
  [[ "$NEED_JEDI" == "1" ]] && dist_sources+=(JEDi)
  [[ "$NEED_TRAJAN" == "1" ]] && dist_sources+=(tapnet)
  checkout_pinned_sources "${dist_sources[@]}"

  if [[ "$NEED_FVMD" == "1" ]]; then
    download_file "$CKPT/torch/hub/checkpoints/pips2_weights.pth" \
      https://github.com/ljh0v0/FVMD-frechet-video-motion-distance/releases/download/pips2_weights/pips2_weights.pth
  fi
  if [[ "$NEED_JEDI" == "1" ]]; then
    download_file "$CKPT/JEDi/vith16.pth.tar" \
      https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar
    download_file "$CKPT/JEDi/ssv2-probe.pth.tar" \
      https://dl.fbaipublicfiles.com/jepa/vith16/ssv2-probe.pth.tar
  fi
  if [[ "$NEED_TRAJAN" == "1" ]]; then
    download_file "$CKPT/TRAJAN/bootstapir_checkpoint_v2.npy" \
      https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.npy
    download_file "$CKPT/TRAJAN/track_autoencoder_ckpt.npz" \
      https://storage.googleapis.com/dm-tapnet/trajan/track_autoencoder_ckpt.npz
  fi
else
  echo "[4/7] Skipping JEDi / FVMD / TRAJAN (pass --suite image_static|image_dynamic or --all)."
fi

# ---------------------------------------------------------------------------
# [5/7] ViPE memory-track weights (memory_loop 30s & 60s)
# ---------------------------------------------------------------------------
if [[ "$NEED_VIPE_MEMORY" == "1" ]]; then
  echo "[5/7] ViPE memory-track weights (Prior-Depth-Anything / GeoCalib / DROID / Feb-2025 UniDepth)..."
  download_file "$CKPT/Prior-Depth-Anything/depth_anything_v2_vitb.pth" \
    https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth
  download_file "$CKPT/Prior-Depth-Anything/prior_depth_anything_vitb.pth" \
    https://huggingface.co/Rain729/Prior-Depth-Anything/resolve/main/prior_depth_anything_vitb.pth
  copy_file "$CKPT/official_metrics/droid.pth" "$CKPT/vipe/droid.pth"
  download_file "$CKPT/vipe/geocalib-pinhole.tar" \
    https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar
  # Official NVIDIA ViPE 1.2 requires the Feb 2025 UniDepthV2 snapshot (52b349b5).
  download_hf_snapshot "lpiccinelli/unidepth-v2-vitl14" "" "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9"
else
  echo "[5/7] Skipping ViPE memory-track extras (pass --suite memory_loop or --all)."
fi

# ---------------------------------------------------------------------------
# [6/7] TransNetV2 (segment_continuity in memory_loop)
# ---------------------------------------------------------------------------
if [[ "$NEED_TRANSNET" == "1" ]]; then
  echo "[6/7] TransNetV2 weights (segment_continuity)..."
  checkout_pinned_sources TransNetV2
  if [[ "$FORCE_DOWNLOAD" == "0" && -s "$CKPT/TransNetV2/transnetv2-pytorch-weights.pth" ]]; then
    echo "  [skip] already present: $CKPT/TransNetV2/transnetv2-pytorch-weights.pth"
  elif [[ "$DRY_RUN" == "1" ]]; then
    echo "  [dry-run] git-lfs pull thirdparty/TransNetV2 and convert TF weights if tensorflow==2.1 is installed"
  else
    transnet_root="$ROOT/thirdparty/TransNetV2"
    if [[ -d "$transnet_root/.git" ]] && command -v git-lfs >/dev/null 2>&1; then
      git -C "$transnet_root" lfs pull || true
    fi
    if [[ -d "$transnet_root/inference-pytorch" ]]; then
      echo "  Converting TensorFlow weights to PyTorch (needs tensorflow==2.1)..."
      if (cd "$transnet_root/inference-pytorch" && "$PYTHON_BIN" convert_weights.py) \
        && [[ -s "$transnet_root/inference-pytorch/transnetv2-pytorch-weights.pth" ]]; then
        cp -f "$transnet_root/inference-pytorch/transnetv2-pytorch-weights.pth" \
          "$CKPT/TransNetV2/transnetv2-pytorch-weights.pth"
      else
        echo "  Warning: TransNetV2 PyTorch conversion skipped (requires tensorflow==2.1); continuing to [7/7]." >&2
        echo "  Convert manually in a TF 2.1 env and copy to $CKPT/TransNetV2/transnetv2-pytorch-weights.pth." >&2
      fi
    else
      echo "  Skipped TransNetV2 conversion; run thirdparty/TransNetV2/inference-pytorch/convert_weights.py manually."
    fi
  fi
else
  echo "[6/7] Skipping TransNetV2 (pass --suite memory_loop or --all)."
fi

# ---------------------------------------------------------------------------
# [7/7] Hugging Face & Torch Hub offline caches (CLIP / DINOv2 / DA3 / MEt3R)
# ---------------------------------------------------------------------------
if [[ "$NEED_CLIP_B16" == "1" || "$NEED_CLIP_B32" == "1" || "$NEED_DINOV2" == "1" || "$NEED_DA3" == "1" || "$NEED_MET3R" == "1" || "$NEED_LEGACY_DAV2_HF" == "1" ]]; then
  echo "[7/7] Hugging Face / Torch Hub caches..."

  if [[ "$NEED_CLIP_B16" == "1" ]]; then
    download_hf_snapshot "openai/clip-vit-base-patch16"
  fi
  if [[ "$NEED_CLIP_B32" == "1" ]]; then
    download_hf_snapshot "openai/clip-vit-base-patch32" "$CKPT/openai--clip-vit-base-patch32"
  fi
  if [[ "$NEED_DINOV2" == "1" ]]; then
    download_hf_snapshot "facebook/dinov2-base"
  fi
  if [[ "$NEED_LEGACY_DAV2_HF" == "1" ]]; then
    download_hf_snapshot "depth-anything/Depth-Anything-V2-Small-hf"
  fi
  if [[ "$NEED_DA3" == "1" ]]; then
    download_hf_snapshot "depth-anything/DA3-GIANT" "$CKPT/DA3-GIANT"
  fi
  if [[ "$NEED_MET3R" == "1" ]]; then
    download_hf_snapshot "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"

    if [[ ! -d "$CKPT/mhamilton723--FeatUp/featup" ]]; then
      if [[ "$DRY_RUN" == "1" ]]; then
        echo "  [dry-run] git fetch mhamilton723/FeatUp@6b5a6c0e -> $CKPT/mhamilton723--FeatUp"
      else
        mkdir -p "$CKPT/mhamilton723--FeatUp"
        git -C "$CKPT/mhamilton723--FeatUp" init -q
        if git -C "$CKPT/mhamilton723--FeatUp" remote get-url origin >/dev/null 2>&1; then
          git -C "$CKPT/mhamilton723--FeatUp" remote set-url origin https://github.com/mhamilton723/FeatUp.git
        else
          git -C "$CKPT/mhamilton723--FeatUp" remote add origin https://github.com/mhamilton723/FeatUp.git
        fi
        git -C "$CKPT/mhamilton723--FeatUp" fetch --depth 1 origin 6b5a6c0e91f75e69194807128dcbc39c3084a30d
        git -C "$CKPT/mhamilton723--FeatUp" checkout --detach FETCH_HEAD
      fi
    else
      echo "  [skip] already present: $CKPT/mhamilton723--FeatUp"
    fi

    download_file "$CKPT/torch/hub/checkpoints/dino16_jbu_stack_cocostuff.ckpt" \
      https://marhamilresearch4.blob.core.windows.net/feature-upsampling-public/pretrained/dino16_jbu_stack_cocostuff.ckpt

    if [[ "$DRY_RUN" == "1" ]]; then
      echo "  [dry-run] torch.hub.load facebookresearch/dino:main dino_deitsmall16 -> $TORCH_HOME/hub"
    else
      "$PYTHON_BIN" - <<'PY'
import os
import sys

try:
    import torch
except ImportError:
    sys.stderr.write(
        "Error: PyTorch is required in PYTHON_BIN to populate the DINO torch.hub cache for MEt3R.\n"
        "Run this script with PYTHON_BIN pointing at your GPU eval environment.\n"
    )
    raise SystemExit(1)

hub_dir = os.path.join(os.environ.get("TORCH_HOME", "ckpt/torch"), "hub")
torch.hub.set_dir(hub_dir)
torch.hub.load("facebookresearch/dino:main", "dino_deitsmall16")
print(f"DINO torch.hub cache ready under {hub_dir}")
PY
    fi
  fi
else
  echo "[7/7] Skipping HF/Torch cache preload (pass --suite <suite>, --hf-cache, or --all)."
fi

echo ""
echo "Done. Checkpoint root: $CKPT"
if [[ "$NEED_MET3R" == "1" || "$NEED_TRANSNET" == "1" ]]; then
  echo "Post-download manual steps (if running the corresponding metrics):"
  if [[ "$NEED_MET3R" == "1" ]]; then
    echo "  - met3r_consistency: build FeatUp CUDA ops: pip install --no-build-isolation -e $CKPT/mhamilton723--FeatUp"
  fi
  if [[ "$NEED_TRANSNET" == "1" ]]; then
    echo "  - segment_continuity: ensure thirdparty/TransNetV2 LFS weights are pulled (or converted to $CKPT/TransNetV2/transnetv2-pytorch-weights.pth)"
  fi
fi
echo "See README.md and thirdparty/README.md for compiled extensions and the full metric ↔ path map."
