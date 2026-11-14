#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

# Prefer the dpvo conda env if present; otherwise fall back to the current python.
DEFAULT_PY="$HOME/miniconda3/envs/dpvo/bin/python"
PYTHON_BIN=${PYTHON_BIN:-$DEFAULT_PY}
if [ ! -x "$PYTHON_BIN" ]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python)
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v python3)
  else
    echo "[ERROR] Could not find a usable Python interpreter." >&2
    exit 1
  fi
fi

WEIGHTS=${WEIGHTS:-"$REPO_ROOT/dpvo.pth"}
IMAGES=${IMAGES:-"$REPO_ROOT/sequences/IMG_0493"}
CALIB=${CALIB:-"$REPO_ROOT/calib/iphone.txt"}
TESTDATA_ROOT=${TESTDATA_ROOT:-"$REPO_ROOT/testdata"}
MODE=${1:-0}
NN_PRECISION=${NN_PRECISION:-fp32}
NN_ACCUMULATION=${NN_ACCUMULATION:-fp32}
PRECISION_ARGS=()
SUFFIX=""
case "$NN_PRECISION" in
  fp32) ;;
  fp16)
    : "${ONNX_MODEL_DIR:?Set ONNX_MODEL_DIR to the converted FP16 ONNX model directory}"
    PRECISION_ARGS=(--nn-precision fp16 --onnx-model-dir "$ONNX_MODEL_DIR")
    SUFFIX="_fp16"
    ;;
  *) echo "[ERROR] NN_PRECISION must be fp32 or fp16" >&2; exit 2 ;;
esac
case "$NN_ACCUMULATION" in
  fp32) ;;
  gemmini-dim32)
    if [ "$NN_PRECISION" != fp16 ]; then
      echo "[ERROR] NN_ACCUMULATION=gemmini-dim32 requires NN_PRECISION=fp16" >&2
      exit 2
    fi
    PRECISION_ARGS+=(--nn-accumulation "$NN_ACCUMULATION")
    SUFFIX+="_dim32"
    ;;
  *) echo "[ERROR] NN_ACCUMULATION must be fp32 or gemmini-dim32" >&2; exit 2 ;;
esac

usage() {
  echo "Usage: NN_PRECISION=fp32|fp16 [ONNX_MODEL_DIR=...] $0 [MODE]"
  echo "  NN_ACCUMULATION=fp32|gemmini-dim32 (default: fp32; gemmini-dim32 requires fp16)"
  echo "  MODE=0  Generate all testdata"
  echo "  MODE=1  Generate dpvo_runner_parity_small"
  echo "  MODE=2  Generate dpvo_python_fast_p16"
  echo "  MODE=3  Generate the EuRoC full-resolution validation golden (FireSim fast.yaml settings)"
  echo "          EUROC_ROOT=<dir with <seq>/mav0/cam0/data> EUROC_SEQ=MH_01_easy FRAME_START=1"
  echo "          EUROC_UNDISTORT=0|1 (default 0: raw pixels, same as the E2E dpvo_runner)"
  echo "          Output: dpvo_python_euroc_mh01_first16_p16 for MH_01_easy from frame 1,"
  echo "                  otherwise dpvo_python_euroc_<seq>_from<start>_16_p16 (override: EUROC_OUTPUT_NAME)"
  echo "  (MODE=0 does not include MODE=3.)"
}

# EuRoC validation golden (X10). Tracker settings follow the FireSim E2E run:
# dpvo_runner config/fast.yaml with PATCHES_PER_FRAME rewritten to 16
# (REMOVAL_WINDOW 16, OPTIMIZATION_WINDOW 7, PATCH_LIFETIME 11, KEYFRAME_THRESH 15.0,
# KEYFRAME_INDEX 4, DAMPED_LINEAR 0.5, BA_ITERATIONS 2, RANDOM centroids), 752x480 input,
# 16 frames. The golden is FP32 (no mixed precision) like the other goldens.
EUROC_ROOT=${EUROC_ROOT:-"$REPO_ROOT/datasets/EUROC"}
EUROC_SEQ=${EUROC_SEQ:-MH_01_easy}
FRAME_START=${FRAME_START:-1}
EUROC_UNDISTORT=${EUROC_UNDISTORT:-0}
EUROC_CALIB=${EUROC_CALIB:-"$REPO_ROOT/calib/euroc.txt"}

euroc_output_name() {
  if [ -n "${EUROC_OUTPUT_NAME:-}" ]; then
    echo "$EUROC_OUTPUT_NAME"
  elif [ "$EUROC_SEQ" = MH_01_easy ] && [ "$FRAME_START" = 1 ]; then
    echo "dpvo_python_euroc_mh01_first16_p16"
  else
    echo "dpvo_python_euroc_${EUROC_SEQ}_from${FRAME_START}_16_p16"
  fi
}

gen_dpvo_python_euroc_p16() {
  local name images undistort_args=()
  name="$(euroc_output_name)${SUFFIX}"
  images="$EUROC_ROOT/$EUROC_SEQ/mav0/cam0/data"
  if [ ! -d "$images" ]; then
    echo "[ERROR] EuRoC image directory not found: $images" >&2
    exit 1
  fi
  if [ "$EUROC_UNDISTORT" != 1 ]; then
    undistort_args=(--skip-undistort)
  fi
  echo "[INFO] Generating $TESTDATA_ROOT/$NN_PRECISION/$name from $images (frame_start=$FRAME_START, undistort=$EUROC_UNDISTORT)"
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_dpvo_python_testdata.py" \
    --weights "$WEIGHTS" \
    --images "$images" \
    --calib "$EUROC_CALIB" \
    "${PRECISION_ARGS[@]}" \
    "${undistort_args[@]}" \
    --output-root "$TESTDATA_ROOT/$NN_PRECISION/$name" \
    --width 752 \
    --height 480 \
    --frame-start "$FRAME_START" \
    --frame-count 16 \
    --patches-per-frame 16 \
    --buffer-size 40 \
    --removal-window 16 \
    --optimization-window 7 \
    --patch-lifetime 11 \
    --keyframe-index 4 \
    --keyframe-thresh 15.0 \
    --motion-model DAMPED_LINEAR \
    --motion-damping 0.5 \
    --centroid-sel-strat RANDOM \
    --seed 7 \
    --max-deferred-frames 1 \
    --dump-state
}

gen_dpvo_runner_parity_small() {
  echo "[INFO] Generating $TESTDATA_ROOT/$NN_PRECISION/dpvo_runner_parity_small${SUFFIX}"
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_dpvo_runner_parity_testdata.py" \
    --weights "$WEIGHTS" \
    --images "$IMAGES" \
    --calib "$CALIB" \
    "${PRECISION_ARGS[@]}" \
    --output-root "$TESTDATA_ROOT/$NN_PRECISION/dpvo_runner_parity_small${SUFFIX}" \
    --width 256 \
    --height 144 \
    --frame-start 1 \
    --frame-count 4 \
    --patches-per-frame 8
}

gen_dpvo_python_fast_p16() {
  echo "[INFO] Generating $TESTDATA_ROOT/$NN_PRECISION/dpvo_python_fast_p16${SUFFIX}"
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_dpvo_python_testdata.py" \
    --weights "$WEIGHTS" \
    --images "$IMAGES" \
    --calib "$CALIB" \
    "${PRECISION_ARGS[@]}" \
    --output-root "$TESTDATA_ROOT/$NN_PRECISION/dpvo_python_fast_p16${SUFFIX}" \
    --frame-count 32 \
    --max-long-edge 256 \
    --patches-per-frame 16 \
    --buffer-size 40 \
    --removal-window 16 \
    --optimization-window 7 \
    --patch-lifetime 11 \
    --seed 7 \
    --dump-state
}

echo "[INFO] NN_PRECISION: $NN_PRECISION (fp16 uses ONNX weights; --weights is unused)"
echo "[INFO] NN_ACCUMULATION: $NN_ACCUMULATION"
echo "[INFO] MODE: $MODE"
echo "[INFO] PYTHON_BIN: $PYTHON_BIN"

case "$MODE" in
  0)
    gen_dpvo_runner_parity_small
    gen_dpvo_python_fast_p16
    ;;
  1)
    gen_dpvo_runner_parity_small
    ;;
  2)
    gen_dpvo_python_fast_p16
    ;;
  3)
    gen_dpvo_python_euroc_p16
    ;;
  *)
    echo "[ERROR] Unsupported MODE: $MODE" >&2
    usage
    exit 1
    ;;
esac
