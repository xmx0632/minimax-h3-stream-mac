#!/bin/zsh
# Usage: zsh 05-reference-audio.zsh [model_dir] <ref.wav>
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/05-reference-audio-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 音频参考（干净条件行 t=1.0） -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 --height 384 --steps 2 --seed 21 --text-tokens 384 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors" \
  --reference-audio "${2:?需要参考音频路径}" --i-understand-experimental
echo "完成：$RUN/output.mp4"
