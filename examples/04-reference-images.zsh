#!/bin/zsh
# Usage: zsh 04-reference-images.zsh [model_dir] <ref1.png> [ref2.png ...]
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/04-reference-images-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 多张参考图（Ref2VA：视觉块 + ref_img 条件行） -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A silver-grey tabby cat sitting on a stone bench in a sunlit greenhouse, cinematic lighting" \
  --width 864 --height 480 --steps 2 --seed 21 --text-tokens 640 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors" \
  $(for r in "${@:2}"; do echo --reference-image "$r"; done) \
  --i-understand-experimental
echo "完成：$RUN/output.mp4"
