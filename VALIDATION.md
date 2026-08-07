# Validation record

English | [简体中文](VALIDATION.zh-CN.md)

Validated on an Apple M4 Mac with 16 GB unified memory, macOS, and the MLX backend.

## Passed

1. **File integrity:** Model sizes, pinned revisions, and SHA-256 hashes matched; all safetensors
   headers were structurally valid.
2. **Object lifecycle:** Text layers 0–49, DiT core blocks 0–49, and AdaLN projections 0–49 loaded
   and released one layer at a time.
3. **Text encoding:** The streamed Qwen3-VL path completed with the real 4-bit weights.
4. **AdaLN:** Modulation tables for all 50 layers were precomputed and reused during sampling.
5. **DiT structure:** Contiguous Q/K/V layout, packed token layout, temporal geometry, and schedules
   matched the publisher's reference fixtures.
6. **Full sampling:** All 16 denoising steps completed; every latent checkpoint was saved atomically
   and could be resumed.
7. **Video VAE:** 124 frames at 640×384 decoded successfully.
8. **Audio VAE:** Audio decoded successfully and was muxed as AAC, 32 kHz, stereo.
9. **Media geometry:** `ffprobe` confirmed H.264, 640×384, 124 frames, 24 fps, 5.167 seconds, and a
   stereo audio track.
10. **Automated tests:** All 49 Python tests passed.

## Measured performance

- DiT step: approximately 169–175 seconds
- 16-step inference: approximately 46 minutes
- Normal complete pipeline: approximately 50–52 minutes
- Checkpoint per step: approximately 3.2 MiB
- All 16 checkpoints: approximately 49 MiB

## Areas requiring separate validation

- Other Apple Silicon chips and memory capacities
- Other macOS, Python, MLX, or `ffmpeg` versions
- Resolutions above 640×384
- Videos longer than 124 frames
- Quality stability across other step counts, prompts, and random seeds
- Thermal throttling and performance during long batch workloads

This record reports measurements from a specific device and does not guarantee performance on every
system or input.
