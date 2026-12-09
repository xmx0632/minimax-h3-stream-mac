# MiniMax H3 Stream Mac

English | [简体中文](README.zh-CN.md)

**Run MiniMax H3 on a 16 GB Apple Silicon Mac with layer-by-layer weight streaming.**

MiniMax H3 Stream Mac is a low-memory video generation toolkit for macOS. Instead of loading the
entire model into unified memory, it indexes monolithic `safetensors` files, loads the text encoder,
AdaLN projections, 50 DiT blocks, and VAE stages in sequence, and releases each group of weights as
soon as its computation finishes.

The repository does not include model weights, and installation never downloads them automatically.

## Verified status

A real-weight, end-to-end run has completed on an **Apple M4 Mac with 16 GB unified memory**:

- Resolution: 640×384
- Video: 124 frames at 24 fps, 5.167 seconds
- Inference: 16 DiT steps
- Audio: AAC, 32 kHz, stereo
- Normal uninterrupted runtime: approximately 50–52 minutes
- Atomic latent checkpoint after every step, with resume support
- Final MP4 verified with `ffprobe` for frame count, frame rate, resolution, duration, and audio track

This is a measured result from one hardware configuration, not a performance or quality guarantee
for every Mac, OS version, background workload, prompt, or seed. Higher resolutions, longer videos,
and other devices remain experimental.

## How it works

- Streams Qwen3-VL text-encoder layers one at a time
- Precomputes AdaLN tables once instead of reloading those weights at every sampling step
- Streams all 50 DiT blocks during each sampling step
- Chunks attention queries while retaining complete keys and values for global context
- Saves every latent checkpoint atomically
- Loads the Video VAE and Audio VAE only after releasing the DiT stage
- Uses `ffmpeg` to mux the final video and stereo audio into MP4

This design trades model-read bandwidth and runtime for the ability to execute a large model within
a constrained unified-memory budget.

## Requirements

- Apple Silicon Mac
- 16 GB or more unified memory recommended
- macOS
- Python 3.11 or newer
- `ffmpeg`
- ComfyUI is not required
- Approximately 37.6 GiB for the complete video and audio model set
- At least 60 GiB of free space recommended on the model volume

Install the base tools with Homebrew:

```bash
brew install python@3.11 ffmpeg
```

## Installation

```bash
git clone https://github.com/AIXF666/minimax-h3-stream-mac.git
cd minimax-h3-stream-mac
./scripts/install.command
```

The installer only creates a local Python virtual environment. It does not download model weights.

Manual installation is also supported:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
```

## Quick start (fresh machine)

```bash
git clone https://github.com/xmx0632/minimax-h3-stream-mac.git && cd minimax-h3-stream-mac
scripts/install.command                                   # venv + editable install
# plain network:
zsh scripts/setup_models.sh                               # everything: 37.6 GiB pinned set + all
                                                          # derived conditioning artifacts (~94 GiB
                                                          # total; idempotent, resumable, see header)
# mainland-China mirror (forwards to huggingface-cli/hf AND this toolkit's pinned-set
# downloader, which reads HUGGING_FACE_BASE_URL):
#   HF_ENDPOINT=https://hf-mirror.com zsh scripts/setup_models.sh
.venv/bin/h3stream doctor                                 # sanity check
.venv/bin/h3stream generate --model-dir models --run-dir runs/demo \
  --output runs/demo/output.mp4 --prompt "..." --width 640 --height 384 \
  --steps 2 --seed 21 --audio --schedule piflow --dwd \
  --transformer models/pih3_transformer_mlx_q4.safetensors \
  --first-frame your-image.png --i-understand-experimental
```

`setup_models.sh` automates the whole provenance table below (skip parts with `SKIP_REF2VA=1` /
`SKIP_FL2VA=1` / `SKIP_TURBO=1`; point `MODEL_DIR` at an external SSD). Scenario-by-scenario runnable scripts live in [`examples/`](examples/).

**AI agents**: operational skills for Codex / Claude Code live in [`skills/`](skills/) (setup, generation modes, verification), indexed by `AGENTS.md` at the repo root and mirrored for Claude Code under `.claude/skills/`.

Expected runtimes and
memory footprints per resolution and mode are collected in [`BENCHMARKS.md`](BENCHMARKS.md).

## One prompt for your AI

On a machine that already has Claude Code or Codex installed, open a terminal in an empty
directory and paste this — it sets up the whole environment and runs a basic generation test:

```text
Clone https://github.com/xmx0632/minimax-h3-stream-mac.git, then set up its full runtime:
read AGENTS.md and the skills under skills/ first and follow them. Install the venv
(scripts/install.command), fetch every model with zsh scripts/setup_models.sh (if downloads
fail, retry with HF_ENDPOINT=https://hf-mirror.com), then verify with
.venv/bin/h3stream doctor and .venv/bin/h3stream verify --model-dir models --audio.
Finally run the basic generation test: zsh examples/01-t2v-640.zsh (expect ~8 minutes on an
M1 Pro), check the output with ffprobe (640x384, ~5.17 s, h264 + AAC), and report the wall
time, peak MLX memory from the log, and the output path. Do not modify any model files.
```

Claude Code picks this up through `CLAUDE.md` + `.claude/skills/`, Codex through `AGENTS.md`;
both route to the same operational manuals in `skills/`.

## Environment check

```bash
.venv/bin/h3stream doctor --model-dir models
.venv/bin/h3stream plan --width 640 --height 384 --seconds 5 --steps 16 --audio
```

`doctor` checks the Mac architecture, memory, free disk space, MLX, and `ffmpeg`. Missing-model
results are expected before the weights have been downloaded.

## Model license and download

Read [`MINIMAX_H3_LICENSE`](MINIMAX_H3_LICENSE) in full before downloading. MiniMax H3 is **not**
licensed under MIT. Its MiniMax H3 Community License Agreement contains territory, use,
redistribution, and commercial terms. You are responsible for determining whether your location and
use are authorized. This project does not provide legal advice.

After accepting the model license:

```bash
.venv/bin/h3stream manifest --audio
.venv/bin/h3stream download \
  --model-dir models \
  --audio \
  --accept-model-license
```

### Where the model files are stored

`--model-dir` is the destination directory. If you run the command above from the repository root,
the files are stored in:

```text
minimax-h3-stream-mac/models/
├── transformer.safetensors      17.4 GiB
├── text_encoder.safetensors     14.7 GiB
├── video_vae.safetensors         4.9 GiB
├── audio_vae.safetensors       577.2 MiB
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── merges.txt
├── vocab.json
├── LICENSE
├── NOTICE
├── MODIFICATIONS.md
└── vision_tower.safetensors       1.2 GiB   (local extraction, see below)
```

Every file below is reproducible on a fresh machine — nothing depends on an unlocated local
artifact. The pinned set downloads from
[ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit)
(revision `9c92735`; `h3stream manifest --json` lists every file's size and SHA-256). The
derived files come from two more public repositories and the two repo scripts:

| File in `models/` | HuggingFace source | Produced by |
|---|---|---|
| transformer / text_encoder / video_vae / audio_vae / tokenizer / `turbo_lora.safetensors` | [ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit) | `h3stream download` |
| `vision_tower.safetensors` (1.19 GB, SHA-256 `91945f8b…`) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `scripts/extract_vision_tower.py` (BF16 `visual.*` copy) |
| `pih3_transformer_mlx_q4.safetensors` (FL2VA 2-step base) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` + [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) → `pi_h3_2step_dwd_adapter_int8_convrot.safetensors` | `scripts/convert_pih3_pruned.py` |
| `pih3_ref2va_mlx_q4.safetensors` (12.65 GB, SHA-256 `e61da410…`) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` + the same Lakonik adapter | `scripts/convert_pih3_pruned.py` |

Fresh-machine recipe after `h3stream download --audio --accept-model-license`:

```bash
# 1. vision tower (needed by --first-frame / --last-frame / --reference-image)
huggingface-cli download Comfy-Org/MiniMax-H3   text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors --local-dir comfy-models
.venv/bin/python scripts/extract_vision_tower.py   --source comfy-models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors   --output models/vision_tower.safetensors

# 2. pi-H3 2-step bases (FL2VA and/or Ref2VA partitions)
huggingface-cli download Comfy-Org/MiniMax-H3   diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors --local-dir comfy-models
huggingface-cli download Lakonik/pi-H3   pi_h3_2step_dwd_adapter_int8_convrot.safetensors --local-dir comfy-models/loras
.venv/bin/python scripts/convert_pih3_pruned.py   --base comfy-models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors   --adapter comfy-models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors   --output models/pih3_ref2va_mlx_q4.safetensors
```

`turbo_lora_v4_600_ema.safetensors` is
[larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) →
`minimax_h3_turbo_v4_step600_ema.safetensors`, verified by SHA-256
(`5f3a626c…`, 779,849,816 bytes — byte-identical to the local copy):

```bash
huggingface-cli download larryvrh/MiniMax-H3-Turbo-Lora \
  minimax_h3_turbo_v4_step600_ema.safetensors --local-dir .
mv minimax_h3_turbo_v4_step600_ema.safetensors models/turbo_lora_v4_600_ema.safetensors
```

The local `models/` directory is ignored by Git and will never be included in a normal commit.

To keep the 37.6 GiB model set on an external SSD, use an absolute path instead:

```bash
.venv/bin/h3stream download \
  --model-dir "/Volumes/H3SSD/MiniMax-H3" \
  --audio \
  --accept-model-license

.venv/bin/h3stream verify \
  --model-dir "/Volumes/H3SSD/MiniMax-H3" \
  --audio \
  --sha256
```

Use the same `--model-dir` path for `doctor`, `verify`, and `generate`. For example:

```bash
.venv/bin/h3stream generate \
  --model-dir "/Volumes/H3SSD/MiniMax-H3" \
  --run-dir runs/computer-demo \
  --output runs/computer-demo/output.mp4 \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 --height 384 --seconds 5 --steps 16 --seed 21 \
  --audio --memory-limit-gib 12.5 \
  --i-understand-experimental
```

The downloader pins the upstream revision, file sizes, and SHA-256 hashes. It supports `.part`
files, HTTP Range requests, retries, and resumable downloads. Repeat the same command after an
interruption.

Verify the completed model set:

```bash
.venv/bin/h3stream verify --model-dir models --audio --sha256
```

## Is ComfyUI required?

No. MiniMax H3 Stream Mac is a standalone Python, MLX, and `ffmpeg` command-line application.
ComfyUI, custom nodes, and a ComfyUI workflow are not required for installation, model download,
generation, checkpoint recovery, audio decoding, or MP4 output.

Installing ComfyUI does not make this command-line path faster. You may keep an existing ComfyUI
installation on the same Mac, but this project does not load it or modify its configuration. A
separate custom-node integration would be required to expose this runner inside the ComfyUI graph.

## Generate a video

The following command matches the verified configuration:

```bash
.venv/bin/h3stream generate \
  --model-dir models \
  --run-dir runs/computer-demo \
  --output runs/computer-demo/output.mp4 \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --width 640 \
  --height 384 \
  --seconds 5 \
  --steps 16 \
  --seed 21 \
  --audio \
  --memory-limit-gib 12.5 \
  --i-understand-experimental
```

`--seconds 5` maps to 124 frames under the model's temporal structure, or approximately 5.17
seconds at 24 fps. The run directory contains:

- `state.json`: current phase and completed step count
- `text_condition.npz`: cached prompt conditioning
- `latents-step-XXXX.npz`: per-step recovery checkpoints
- The final MP4

After an interruption, run the exact same command to resume from the newest checkpoint. To start
over, choose a new `--run-dir` or pass `--no-resume` explicitly.

### Keyframe image-to-video (FL2VA)

`--first-frame` anchors one image at the video's start; adding `--last-frame` anchors a
second image at the end (the first is stretched onto the canvas, the second cover-cropped
onto it). Either flag works alone or together. Each keyframe's VAE latent becomes a noised
anchor row pinned at `t = 0.999` for every step; the model sees both ends and generates the
motion between them.

### Reference images (Ref2VA)

`--reference-image <path>` (repeatable) conditions the generation on content references through
**both** trained paths: each image goes through the Qwen3-VL vision tower into the text
sequence as a `"<Picture i>: "` vision block, **and** its VAE latent packs as extra condition
rows (`ref_img`) on the reference's own aspect-normalized grid, noised to `t = 0.999` and
pinned there for every step. The references shape subject and style; they never become frames
of the video and the target rows are never overwritten.

For the trained-for-references behaviour point `--transformer` at the converted Ref2VA
partition base (see below) — the production-validated combination is that base plus the
pi-H3 2-step DWD adapter. For character work the reference prompt convention is the
six-segment structure (subject_definitions → summary → retention_analysis →
detailed_description → overall_soundscape → non_diegetic_music) with dialogue as
`<d>[Chinese] line.</d>`; any plain prompt also works.

### Reference audio (Ref2VA)

`--reference-audio <path>` (repeatable) adds an audio reference: the conditioner sees a bare
`"<Audio j>: "` label (audio never enters the vision tower), while the reference's audio-VAE
latent packs as **clean** stereo condition rows pinned at timestep 1.0 ahead of the target
audio — the whole target timeline shifts past the reference's span. Works with or without
`--reference-image`.

References and keyframes are mutually exclusive for now (`--reference-*` cannot be combined
with `--first-frame`/`--last-frame`).

### Shared setup and a full example

Every image/audio conditioning flag needs the Qwen3-VL vision tower for its text-side vision
blocks (audio-only references skip it but the file must exist). The keyframe flags
additionally encode latents through the video VAE's spatial encoder. The plain text-to-video
path is untouched — the same request without any conditioning flag produces byte-identical
output. A first-frame example (add `--last-frame` / `--reference-image` / `--reference-audio`
as needed):

The tower weights are not part of the pinned download; produce them once, read-only, from the
serving ComfyUI text-encoder checkpoint (BF16 `visual.*` subtree, ~1.2 GB):

```bash
.venv/bin/python scripts/extract_vision_tower.py \
  --source /path/to/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --output models/vision_tower.safetensors
```

```bash
.venv/bin/h3stream generate \
  --model-dir models \
  --run-dir runs/first-frame-demo \
  --output runs/first-frame-demo/output.mp4 \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --first-frame first-frame.png \
  --width 640 --height 384 --seconds 5 --steps 2 --seed 21 \
  --schedule piflow --dwd --transformer models/pih3_transformer_mlx_q4.safetensors \
  --audio \
  --i-understand-experimental
```

Every conditioning image adds text-encoder rows on top of the prompt: `(resized height / 32) *
(resized width / 32)` vision tokens plus a short `<Picture n>:` label (249 rows for one
640×384 image). `--text-tokens` therefore defaults to `auto`: before the run starts the CLI
counts the prompt and every conditioning image, then sets the budget to the next multiple of
64 — never below 256 or above 2048, and it refuses to start when even that is not enough.
Pass an integer only to enforce a stricter cap; `h3stream plan --model-dir models …` prints
what `auto` decided. Large reference images can still exceed 2048 on their own (a 1672×941
image is 1,511 rows): the run then refuses to start and names the largest size each image can
keep. The run directory additionally caches `text_condition_i2v.npz`
(keyframes) or `text_condition_refs.npz` (references), keyed on the prompt *and* every
conditioning file's bytes. The tower port can be cross-checked against a plain-torch
reference any time: `scripts/verify_vision_reference.py` (writes the reference from the
serving checkpoint, run inside the ComfyUI venv) followed by
`scripts/compare_vision_port.py` (this venv; fp32 agreement is ~2e-5 relative).

## Performance notes

Measured on the 16 GB Mac across the validated resolution ladder (2-step pi-H3 + DWD + audio,
5.17 s clips):

| Canvas | Mode | Wall time | Peak MLX active |
|---|---|---|---|
| 640×384 | T2V / keyframes / references | 0.13–0.15 h (8–9 min) | ~1.6 GiB |
| 864×480 | references (ref2va base) | 0.28 h (17 min) | 2.59 GiB |
| 1344×768 | T2V | 1.06 h (64 min) | 3.36 GiB |
| 1344×768 | references (ref2va base) | 1.11 h (67 min) | 4.18 GiB |

A DiT step costs ~2 minutes at 640×384, ~8 minutes at 864×480 and ~33 minutes at 1344×768 —
global attention grows super-linearly with the packed row count, while the conditioning itself
adds only ~3 minutes of encode/decode around it. The original 16-step configuration at 640×384
still runs about 50–52 minutes end to end.

The low-memory design rereads the DiT core at every step. A 16-step run therefore requests roughly
180 GB (about 168 GiB) of logical model reads. Reads are not SSD writes; the 16 recovery checkpoints
written by one run total only about 50 MiB.

## Known limitations

- Apple Silicon and MLX only
- The verified resolution range is 640×384 through 1344×768 (the model's released 768-short-edge
  budget). At 1344×768 expect ~65 minutes per clip and roughly +200 MB of swap per run
  (lower resolutions leave swap flat); detail gains over 480p are real (+54% normalized
  sharpness vs 640×384) but eye-scale identity details still soften at 480p
- The primary verified configuration is 640×384, 124 frames, and 16 steps
- Visual quality, motion consistency, and audio content depend on the model, prompt, and seed
- Global attention cannot generate unrelated tiles independently like a CNN scan
- On a 16 GB Mac, close other memory-heavy applications and prevent sleep during generation
- The model-license restrictions remain separate from this toolkit's MIT license

## Development and testing

```bash
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

See [`VALIDATION.md`](VALIDATION.md) for measured validation, [`RELEASE_NOTES.md`](RELEASE_NOTES.md)
for release details, and [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines.

## Licenses

The toolkit code is available under the [MIT License](LICENSE):

```text
Copyright (c) 2026 AI小风
```

`src/minimax_h3_mlx/` is derived from PipeNetwork's Apache-2.0 implementation. See
[`PIPE_NETWORK_LICENSE`](PIPE_NETWORK_LICENSE) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

MiniMax H3 weights and quantized derivatives remain governed by the MiniMax H3 Community License
Agreement. See [`MINIMAX_H3_LICENSE`](MINIMAX_H3_LICENSE),
[`MINIMAX_H3_NOTICE`](MINIMAX_H3_NOTICE), and
[`MINIMAX_H3_QUANT_MODIFICATIONS.md`](MINIMAX_H3_QUANT_MODIFICATIONS.md).
