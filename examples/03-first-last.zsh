#!/bin/zsh
# Usage: zsh 03-first-last.zsh [model_dir] <first.png> <last.png>
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/03-first-last-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 首尾帧锚定 -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 --height 384 --steps 2 --seed 21 --text-tokens 640 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors" \
  --first-frame "${2:?需要首帧图片}" --last-frame "${3:?需要尾帧图片}" \
  --i-understand-experimental
echo "完成：$RUN/output.mp4"
