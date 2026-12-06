# Measured benchmarks (baseline reference)

All numbers below were measured on the reference machine with this toolkit, as a baseline for
planning runs on similar hardware. Everything is one clip of 124 frames / 5.17 s at 24 fps with
audio, 2-step pi-H3 + DWD unless noted.

## Environment

| Item | Value |
|---|---|
| Machine | MacBook Pro, M1 Pro, 16 GB unified memory |
| OS | macOS 27.0.1 |
| MLX | 0.32.5 |
| Storage | External SSD (APFS, ~975 MB/s read); models and repo on the same volume |
| MLX limits | memory 12.5 GiB, cache 256 MiB |
| Method | Wall time from the runner; peak memory is the max `MLX active` logged across phases; swap is `vm.swapusage` before/after each run |

## Wall time and memory by mode

| Mode | Canvas | Wall time | DiT steps (s) | Peak MLX active | Swap delta |
|---|---|---|---|---|---|
| T2V | 640×384 | 0.13 h (~7.8 min) | ~225 + ~225 | ~1.5 GiB | 0 |
| First-frame I2V | 640×384 | 0.14 h (~8.4 min) | ~229 + ~247 | 1.57 GiB | −32 MB |
| First+last keyframes | 640×384 | 0.15 h (~9 min) | — | ~1.6 GiB | ~0 |
| 2 reference images (FL2VA base) | 640×384 | 0.14 h | — | ~1.6 GiB | ~0 |
| Reference audio (207 latents) | 640×384 | 0.14 h | — | ~1.6 GiB | ~0 |
| First-frame I2V, 1-step uniform (VAE decode) | 640×384 | 0.12 h | ~230 | ~1.6 GiB | ~0 |
| 2 reference images (Ref2VA base) | 864×480 | 0.28 h (~17 min) | 475 + 504 | ~1.8 GiB (steps) | −176 MB |
| 1 reference image (Ref2VA base) | 864×480 | 0.28 h | ~475 + ~499 | 2.59 GiB | ~0 |
| T2V | 1344×768 | 1.06 h (~64 min) | 1845 + 1951 | 3.36 GiB | ≈ +200 MB |
| 1 reference image (Ref2VA base) | 1344×768 | 1.11 h (~67 min) | 1917 + 2018 | 4.18 GiB | ≈ +200 MB |
| T2V, original 16-step schedule | 640×384 | ~50–52 min | 16 × ~175 | ~1.5 GiB | 0 |

## Reading the numbers

- **Resolution dominates.** One DiT step costs ~2 min at 640×384, ~8 min at 864×480 and ~33 min
  at 1344×768 — global attention grows super-linearly with the packed row count (≈16k / 38k
  rows). Conditioning itself adds only ~3 minutes of encode/decode around the steps.
- **Memory is not the constraint on 16 GB.** Peak MLX active stays ≤4.2 GiB at the largest
  canvas; the streaming leases keep each stage small.
- **Swap stays flat through 864×480** (small negative deltas from page-cache churn); at
  1344×768 expect roughly +200 MB per ~65-minute run.
- **Quality scales with canvas.** Normalized (same-width) Laplacian sharpness of the 1344×768
  output is +54% over native 640×384 for the same prompt; conditioning fidelity numbers are in
  the issue tracker (e.g. keyframe anchoring 26–28 dB PSNR at the anchored frames, reference
  following 17–24 dB against the reference image).
- **One-off model preparation** (not per-run): Ref2VA base conversion 189 s; vision-tower
  extraction ~1 min; text-side vision encoding adds ~3.5 min to any conditioned run.

A practical production cadence on this class of machine: draft at 864×480 (~17 min/clip) and
finish at 1344×768 (~65 min/clip).
