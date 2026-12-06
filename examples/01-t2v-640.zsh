#!/bin/zsh
# Usage: zsh 01-t2v-640.zsh [model_dir] 
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/01-t2v-640-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 纯文生视频 640×384，2 步 pi-H3 + DWD -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 --height 384 --steps 2 --seed 21 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors" \
  --i-understand-experimental
echo "完成：$RUN/output.mp4"
