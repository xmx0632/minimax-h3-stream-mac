#!/bin/zsh
# Usage: zsh 08-reference-768p.zsh [model_dir] <ref.png>
set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"
MODEL_DIR="${1:-models}"
RUN="runs/08-reference-768p-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "== 参考图 1344×768（模型最大画幅） -> $RUN"
.venv/bin/h3stream generate \
  --model-dir "$MODEL_DIR" --run-dir "$RUN" --output "$RUN/output.mp4" \
  --prompt "A silver-grey tabby cat sitting on a stone bench in a sunlit greenhouse, cinematic lighting" \
  --width 1344 --height 768 --steps 2 --seed 21 --text-tokens 512 --audio \
  --schedule piflow --dwd --transformer "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors" \
  --reference-image "${2:?需要参考图}" --i-understand-experimental
echo "完成：$RUN/output.mp4"
