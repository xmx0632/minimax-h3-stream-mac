#!/bin/zsh
# Usage: zsh 06-refs-image-plus-audio.zsh [model_dir] <ref.png> <ref.wav>
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/06-refs-image-plus-audio-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 参考图 + 音频参考组合 -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A silver-grey tabby cat sitting on a stone bench in a sunlit greenhouse, cinematic lighting" \
  --width 864 --height 480 --steps 2 --seed 21 --text-tokens 640 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors" \
  --reference-image "${2:?需要参考图}" --reference-audio "${3:?需要参考音频}" \
  --i-understand-experimental
echo "完成：$RUN/output.mp4"
