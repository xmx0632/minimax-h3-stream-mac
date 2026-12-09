---
name: h3-video-setup
description: "Build the MiniMax-H3 streaming video environment end to end on Apple Silicon (install venv, download all models incl. the derived conditioning artifacts, optional hf-mirror for mainland China). Triggers: 搭建环境, 装环境, setup, install, download models, 模型下载, 镜像下载, fresh machine, new machine."
---

# H3 streaming video: environment setup

Goal: a working `h3stream` CLI with every model this toolkit uses, on Apple Silicon
(16 GB works; ~100 GB free disk for the full set).

## Steps

1. Clone and install:
   ```bash
   git clone https://github.com/xmx0632/minimax-h3-stream-mac.git && cd minimax-h3-stream-mac
   scripts/install.command        # creates .venv, editable install
   ```
2. Fetch ALL models with the one-shot script (idempotent, resumable; safe to re-run after any interruption):
   ```bash
   zsh scripts/setup_models.sh
   ```
   It downloads the 37.6 GiB pinned MLX set, then derives: `models/vision_tower.safetensors`
   (image conditioning), `models/pih3_transformer_mlx_q4.safetensors` (FL2VA 2-step base),
   `models/pih3_ref2va_mlx_q4.safetensors` (Ref2VA base), optional turbo LoRA. Total ~94 GiB.
   - Skip parts: `SKIP_REF2VA=1`, `SKIP_FL2VA=1`, `SKIP_TURBO=1`
   - External SSD: `MODEL_DIR=/Volumes/<ssd>/models zsh scripts/setup_models.sh`
   - Mainland-China mirror: `HF_ENDPOINT=https://hf-mirror.com zsh scripts/setup_models.sh`
3. Sanity checks:
   ```bash
   .venv/bin/h3stream doctor
   .venv/bin/h3stream verify --model-dir models --audio --sha256
   ```

## Notes

- Every artifact has a verified public HuggingFace source; the provenance table and
  per-artifact commands are in README (「Where the model files are stored」/「模型下载后放在哪里」).
- Failed partial downloads resume; never delete `models/` to "retry".
- Expect ~3 min for base conversion (x2) and ~1 min for tower extraction on an M1 Pro.
