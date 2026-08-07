# MiniMax H3 Stream Mac 0.1.0

[English](RELEASE_NOTES.md) | 简体中文

发布日期：2026-08-07

首个公开版本。源码采用 MIT License，模型权重不包含在仓库或发行包中。

## 主要功能

- 面向 Apple Silicon 16GB 统一内存的逐层流式执行；
- 固定 revision、大小和 SHA-256 的模型清单；
- 支持 HTTP Range、重试、`.part` 和原子提交的断点下载；
- 逐层 Qwen3-VL 文字编码；
- AdaLN 一次性预计算；
- 50 个 DiT block 的逐块加载和 Query 分块注意力；
- 每个采样步保存 latent，可在中断后恢复；
- Video VAE 与 Audio VAE 分阶段加载；
- 通过 `ffmpeg` 输出带双声道音频的 MP4；
- 环境诊断、空间预检、参数规划和完整模型校验。

## 真实权重验证

已在 Apple M4、16GB 统一内存的 Mac 上完成以下端到端生成：

- 640×384；
- 124 帧；
- 24 fps；
- 5.167 秒；
- 16 个 DiT step；
- H.264 视频；
- AAC、32 kHz、双声道音频；
- 正常连续运行约 50–52 分钟。

最终文件已使用 `ffprobe` 核对分辨率、帧数、帧率、时长和音轨。Python 测试套件共49项，
并完成语法编译、wheel/sdist 构建及独立命令入口验证。

## 关键修复

- 修正 H3 transformer 连续 Q/K/V 权重的拆分布局，解决纹理化、无法辨认的输出；
- 为最短5帧视频补齐 VAE 时间 latent，避免解码失败；
- 修正带音频封装时丢失最后一帧的问题；
- 后台任务显式包含 Homebrew `ffmpeg` 路径。

## 发布边界

- 不上传约 37.6 GiB 模型权重；
- 不上传本地运行目录、检查点或生成视频；
- 不承诺其他机型、系统负载或参数具有相同速度和画质；
- MiniMax H3 权重继续受其 Community License Agreement 约束。
