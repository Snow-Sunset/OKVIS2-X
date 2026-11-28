#!/usr/bin/env bash
# Convert HFNet local & global ONNX models into TensorRT .engine files.
# Usage:
#   bash tools/convert_hfnet_trt.sh [/path/to/hfnet_dir] [output_dir]
#
# Defaults:
#   HFNET_DIR=/home/gc/slam_project/visual_slam/hfnet
#   OUTPUT_DIR=<repo_root>/model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HFNET_DIR="${1:-/home/gc/slam_project/visual_slam/hfnet}"
OUT_DIR="${2:-${REPO_ROOT}/model}"

TRTEXEC="${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}"
if [ ! -x "$TRTEXEC" ]; then
  echo "[ERROR] trtexec not found. Please install TensorRT (libnvinfer-bin) or set TRTEXEC=/path/to/trtexec."
  exit 1
fi

mkdir -p "$OUT_DIR"

# TensorRT 11+ uses Strongly Typed networks by default and removed --fp16.
EXTRA_FLAGS=()
if "$TRTEXEC" --help 2>&1 | grep -q -- "--fp16"; then
  EXTRA_FLAGS+=(--fp16)
fi

LOCAL_ONNX="${HFNET_DIR}/hfnet_full_local.onnx"
LOCAL_ENGINE="${OUT_DIR}/hfnet_full_local_640x480_fp16.engine"
GLOBAL_ONNX="${HFNET_DIR}/hfnet-onnx-float/hfnet.onnx"
GLOBAL_ENGINE="${OUT_DIR}/hfnet_global_640x480_fp16.engine"

if [ ! -f "$LOCAL_ONNX" ]; then
  echo "[ERROR] Local ONNX not found: $LOCAL_ONNX"
  exit 1
fi

echo "[1/2] Building local HFNet TensorRT engine..."
"$TRTEXEC" \
  --onnx="$LOCAL_ONNX" \
  --saveEngine="$LOCAL_ENGINE" \
  "${EXTRA_FLAGS[@]}" \
  --skipInference

echo "  -> Saved: $LOCAL_ENGINE"

if [ -f "$GLOBAL_ONNX" ]; then
  echo "[2/2] Building global HFNet (NetVLAD 4096-D) TensorRT engine..."
  # Run from hfnet-onnx-float/ so TensorRT resolves external weights (hfnet.data).
  (
    cd "${HFNET_DIR}/hfnet-onnx-float"
    "$TRTEXEC" \
      --onnx="hfnet.onnx" \
      --saveEngine="$GLOBAL_ENGINE" \
      "${EXTRA_FLAGS[@]}" \
      --skipInference
  )
  echo "  -> Saved: $GLOBAL_ENGINE"
else
  echo "[WARN] Global ONNX not found at $GLOBAL_ONNX; skipping global engine."
fi

echo "[DONE] TensorRT engines saved in: $OUT_DIR"
ls -lh "$OUT_DIR"/*.engine
