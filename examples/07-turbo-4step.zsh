#!/bin/zsh
# Usage: zsh 07-turbo-4step.zsh [model_dir] 
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/07-turbo-4step-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== Turbo 4 步 LoRA（uniform 调度，VAE 解码） -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 --height 384 --steps 4 --seed 21 --audio --schedule uniform \
  --lora "$MODEL_DIR/turbo_lora_v4_600_ema.safetensors" \
  --i-understand-experimental
echo "完成：$RUN/output.mp4"
