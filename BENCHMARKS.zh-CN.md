# 实测基准（基线参考）

以下全部为本机用本工具实测的数据，可作为同类硬件规划产能的基线参考。除特别注明外，均为单条
124 帧 / 5.17 秒 / 24 fps / 带音频 / 2 步 pi-H3 + DWD 成片。

## 环境

| Item | Value |
|---|---|
| 机型 | MacBook Pro，M1 Pro，16GB 统一内存 |
| 系统 | macOS 27.0.1 |
| MLX | 0.32.5 |
| 存储 | 外置 SSD（APFS，实测读约 975MB/s），模型与仓库同卷 |
| MLX 限制 | 内存 12.5 GiB，缓存 256 MiB |
| 口径 | 耗时取 runner 全程；峰值内存取日志中 `MLX active` 最大值；swap 为每轮运行前后 `vm.swapusage` 差值 |

## 各方式耗时与内存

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

## 怎么读这些数

- **分辨率是主导因素。** One DiT step costs ~2 min at 640×384, ~8 min at 864×480 and ~33 min
  at 1344×768 — global attention grows super-linearly with the packed row count (≈16k / 38k
  rows). Conditioning itself adds only ~3 minutes of encode/decode around the steps.
- **16GB 上内存不是瓶颈。** Peak MLX active stays ≤4.2 GiB at the largest
  canvas; the streaming leases keep each stage small.
- **swap 到 864×480 都无增量** (small negative deltas from page-cache churn); at
  1344×768 expect roughly +200 MB per ~65-minute run.
- **画质随画幅提升。** Normalized (same-width) Laplacian sharpness of the 1344×768
  output is +54% over native 640×384 for the same prompt; conditioning fidelity numbers are in
  the issue tracker (e.g. keyframe anchoring 26–28 dB PSNR at the anchored frames, reference
  following 17–24 dB against the reference image).
- **一次性模型准备** (not per-run): Ref2VA base conversion 189 s; vision-tower
  extraction ~1 min; text-side vision encoding adds ~3.5 min to any conditioned run.

这类机器上的实用产能节奏：864×480 出草稿（约 17 分钟/条），1344×768 出成片（约 65 分钟/条）。
