#!/bin/zsh
# One-shot model setup: pinned MLX set + every derived conditioning artifact.
#
# Idempotent: each artifact is skipped when its output already exists (with the
# expected size), so re-running after an interruption resumes where it stopped.
# Downloads are resumable end to end (`h3stream download` and `huggingface-cli`
# both continue partial files).
#
# Total download budget on an empty machine:
#   pinned MLX set            37.6 GiB   (ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit)
#   vision-tower source TE    14.6 GiB   (Comfy-Org/MiniMax-H3)
#   FL2VA pruned base         19.5 GiB   (Comfy-Org/MiniMax-H3)
#   Ref2VA pruned base        19.5 GiB   (Comfy-Org/MiniMax-H3)
#   pi-H3 2-step DWD adapter   2.0 GiB   (Lakonik/pi-H3)
#   turbo LoRA v4 EMA (opt.)   0.7 GiB   (larryvrh/MiniMax-H3-Turbo-Lora)
#
# Layout: run from anywhere; MODEL_DIR (default `models` inside the repo clone) and
# CACHE_DIR (default `comfy-models`) can point elsewhere for external-SSD setups, e.g.
#   MODEL_DIR=/Volumes/H3SSD/models zsh scripts/setup_models.sh
#
# Flags (environment variables):
#   SKIP_REF2VA=1   skip the Ref2VA partition base (reference conditioning)
#   SKIP_FL2VA=1    skip the FL2VA pi-H3 base       (keyframe / 2-step DWD)
#   SKIP_TURBO=1    skip the turbo LoRAs            (default: turbo_lora.safetensors
#                    ships with the pinned set; only the v4 EMA variant is optional here)

set -eu
SCRIPT_DIR="${0:A:h}"
PROJECT_DIR="${SCRIPT_DIR:h}"
cd "${PROJECT_DIR}"

# Mainland-China mirror: set HF_ENDPOINT (standard huggingface_hub variable) before running,
# e.g.  HF_ENDPOINT=https://hf-mirror.com zsh scripts/setup_models.sh
# It is forwarded to both huggingface-cli/hf and this toolkit's pinned-set downloader.
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  export HF_ENDPOINT
  export HUGGING_FACE_BASE_URL="${HF_ENDPOINT}"
  echo "使用 HuggingFace 镜像：$HF_ENDPOINT"
fi

MODEL_DIR="${MODEL_DIR:-models}"
CACHE_DIR="${CACHE_DIR:-comfy-models}"
VENV_PY=".venv/bin/python"
[[ -x "$VENV_PY" ]] || { echo "先运行 scripts/install.command 建立虚拟环境"; exit 1; }

hf_get() {  # hf_get <repo> <file-in-repo> <dest-path>
  local repo="$1" src="$2" dest="$3"
  if [[ -s "$dest" ]]; then
    echo "已存在 $(basename "$dest")，跳过下载"
    return 0
  fi
  mkdir -p "${dest:h}"
  echo "下载 $repo/$src -> $dest"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" "$src" --local-dir "${dest:h}" --include "$src"
    [[ -f "${dest:h}/${src}" ]] && mv "${dest:h}/${src}" "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" "$src" --local-dir "${dest:h}"
    [[ -f "${dest:h}/${src}" ]] && mv "${dest:h}/${src}" "$dest"
  else
    echo "缺少 huggingface-cli/hf，先执行：.venv/bin/pip install 'huggingface_hub[cli]'" >&2
    exit 1
  fi
}

expect_size() {  # expect_size <path> <bytes>
  local path="$1" want="$2" have
  [[ -f "$path" ]] || { echo "缺失 $path" >&2; exit 1; }
  have=$(stat -f %z "$path")
  [[ "$have" == "$want" ]] || { echo "$path 大小 $have != 预期 $want" >&2; exit 1; }
}

echo "== 1/4 固定 MLX 模型集（37.6 GiB，断点续传）"
if [[ -f "$MODEL_DIR/transformer.safetensors" && -f "$MODEL_DIR/audio_vae.safetensors" ]]; then
  echo "固定集已存在，跳过（如需校验运行 h3stream verify --sha256）"
else
  "$VENV_PY" -m h3stream download --model-dir "$MODEL_DIR" --audio --accept-model-license
fi

echo "== 2/4 视觉塔（图像条件 --first-frame/--last-frame/--reference-image 需要）"
if [[ -f "$MODEL_DIR/vision_tower.safetensors" ]]; then
  echo "models/vision_tower.safetensors 已存在，跳过"
else
  hf_get Comfy-Org/MiniMax-H3 \
    text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    "$CACHE_DIR/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
  "$VENV_PY" scripts/extract_vision_tower.py \
    --source "$CACHE_DIR/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
    --output "$MODEL_DIR/vision_tower.safetensors"
fi

echo "== 3/4 pi-H3 2 步 DWD 基座（--transformer 需要）"
# fetch the shared adapter only when at least one conversion actually runs
need_fl2va=0; need_ref2va=0
[[ -z "${SKIP_FL2VA:-}"   && ! -f "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors" ]] && need_fl2va=1
[[ -z "${SKIP_REF2VA:-}"  && ! -f "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors"     ]] && need_ref2va=1
if [[ "$need_fl2va" == 1 || "$need_ref2va" == 1 ]]; then
  hf_get Lakonik/pi-H3 \
    pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
    "$CACHE_DIR/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"
  expect_size "$CACHE_DIR/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors" 2192176240
fi

if [[ -z "${SKIP_FL2VA:-}" ]]; then
  if [[ -f "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors" ]]; then
    echo "models/pih3_transformer_mlx_q4.safetensors 已存在，跳过"
  else
    hf_get Comfy-Org/MiniMax-H3 \
      diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
      "$CACHE_DIR/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    expect_size "$CACHE_DIR/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" 20970379616
    "$VENV_PY" scripts/convert_pih3_pruned.py \
      --base "$CACHE_DIR/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" \
      --adapter "$CACHE_DIR/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors" \
      --output "$MODEL_DIR/pih3_transformer_mlx_q4.safetensors"
  fi
fi

if [[ -z "${SKIP_REF2VA:-}" ]]; then
  if [[ -f "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors" ]]; then
    echo "models/pih3_ref2va_mlx_q4.safetensors 已存在，跳过"
  else
    hf_get Comfy-Org/MiniMax-H3 \
      diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
      "$CACHE_DIR/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    expect_size "$CACHE_DIR/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" 20970379616
    "$VENV_PY" scripts/convert_pih3_pruned.py \
      --base "$CACHE_DIR/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
      --adapter "$CACHE_DIR/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors" \
      --output "$MODEL_DIR/pih3_ref2va_mlx_q4.safetensors"
  fi
fi

echo "== 4/4 可选 Turbo LoRA（v4 EMA 变体）"
if [[ -z "${SKIP_TURBO:-}" ]]; then
  hf_get larryvrh/MiniMax-H3-Turbo-Lora \
    minimax_h3_turbo_v4_step600_ema.safetensors \
    "$MODEL_DIR/turbo_lora_v4_600_ema.safetensors"
  expect_size "$MODEL_DIR/turbo_lora_v4_600_ema.safetensors" 779849816
fi

echo
echo "完成。生成的模型清单："
ls -lh "$MODEL_DIR" | sed 's/^/  /'
echo
echo "缓存目录 $CACHE_DIR（约 56 GiB 源文件）确认一切正常后可删除。"
echo "验证：.venv/bin/h3stream doctor && .venv/bin/h3stream verify --model-dir $MODEL_DIR --audio --sha256"
