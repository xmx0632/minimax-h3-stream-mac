---
name: h3-video-verify
description: "Verify and benchmark H3 generation outputs - ffprobe, frame extraction, PSNR against references, identity-marker signatures across frames, swap/memory deltas, and the T2V byte-identity regression. Triggers: 验证, 质检, 对比, verify output, benchmark, psnr, 一致性, consistency check."
---

# H3 streaming video: output verification

## Container check
```bash
ffprobe -v error -show_entries format=duration:stream=codec_type,width,height,sample_rate \
  -of default=noprint_wrappers=1 <output.mp4>
```
Expect video at the requested WxH, 24 fps, ~5.17 s, plus AAC 32 kHz stereo when `--audio`.

## Frame extraction — one -vf only
```bash
ffmpeg -y -loglevel error -i out.mp4 -vf "select=eq(n\\,0)" -frames:v 1 f0.png
```
A second `-vf` OVERRIDES the first (classic trap): combine filters comma-separated
(`"select=eq(n\\,60),scale=640:384"`).

## Fidelity metrics
- Keyframe anchoring: PSNR(frame 0 vs first input) and PSNR(last frame vs last input) —
  good runs land 26–28 dB against their own anchor and ~10 dB against the other.
- Reference following: PSNR vs reference (17–24 dB typical; reference ≠ anchor so exact match
  is not expected) + identity-marker signatures: count marker-coloured pixels per sampled
  frame (e.g. a cobalt collar: `b>r+35 and b>g+25`) — presence across all sampled frames with
  no colour swap = consistency holds.
- Normalized sharpness across resolutions: resize to a common width first, then compare
  Laplacian variance.

## Resource deltas
- Swap: `sysctl vm.swapusage` before/after — flat through 864×480; ~+200 MB per 768p run.
- Peak MLX memory: max `active X GiB` line in the run log.

## T2V byte-identity regression
Same request (`--width 640 --height 384 --steps 2 --seed 21 --audio --schedule piflow --dwd
--transformer models/pih3_transformer_mlx_q4.safetensors`) must always MD5 to
`da10e2e04ea51660481d4841a65cb8f9`. Run it after touching anything in the T2V path.

Reference numbers for everything: `BENCHMARKS.md` / `BENCHMARKS.zh-CN.md`.
