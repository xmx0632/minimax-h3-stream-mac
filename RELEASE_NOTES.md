# MiniMax H3 Stream Mac 0.1.0

English | [简体中文](RELEASE_NOTES.zh-CN.md)

Release date: August 7, 2026

This is the first public release. The source code is available under the MIT License. Model weights
are not included in the repository or distribution packages.

## Highlights

- Layer-by-layer execution designed for 16 GB Apple Silicon unified memory
- Model manifest with pinned revisions, sizes, and SHA-256 hashes
- Resumable downloads with HTTP Range, retries, `.part` files, and atomic completion
- Streamed Qwen3-VL text encoding
- One-time AdaLN precomputation
- Streaming of all 50 DiT blocks with query-chunked attention
- Per-step latent checkpoints and interruption recovery
- Stage-isolated Video VAE and Audio VAE loading
- Stereo-audio MP4 output through `ffmpeg`
- Environment diagnosis, storage preflight, parameter planning, and full model verification

## Real-weight validation

The following end-to-end generation completed on an Apple M4 Mac with 16 GB unified memory:

- 640×384
- 124 frames
- 24 fps
- 5.167 seconds
- 16 DiT steps
- H.264 video
- AAC, 32 kHz, stereo audio
- Approximately 50–52 minutes under normal uninterrupted execution

The final file was checked with `ffprobe` for resolution, frame count, frame rate, duration, and audio
track. The 49-test Python suite also passed, along with syntax compilation, wheel/sdist builds, and
the installed command entry point.

## Important fixes

- Corrected the contiguous Q/K/V weight split in the H3 transformer, fixing texture-like,
  unrecognizable output
- Padded the temporal VAE latent for the shortest five-frame video case
- Preserved the final video frame when muxing audio
- Added the Homebrew `ffmpeg` path to detached macOS background execution

## Release boundaries

- The approximately 37.6 GiB model set is not uploaded
- Local runs, checkpoints, and generated videos are not uploaded
- Performance and quality are not guaranteed across other devices, software versions, or parameters
- MiniMax H3 weights remain governed by the MiniMax H3 Community License Agreement
