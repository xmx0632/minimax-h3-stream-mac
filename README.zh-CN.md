# MiniMax H3 Stream Mac

[English](README.md) | 简体中文

**在 16GB Apple Silicon Mac 上，以逐层流式加载运行 MiniMax H3。**

本项目是一个面向 macOS 的低内存 MiniMax H3 视频生成工具。它不会把完整模型同时放入统一
内存，而是对单体 `safetensors` 建立索引，依次加载文字编码器、AdaLN、50 个 DiT block
和 VAE 阶段，并在每层计算结束后释放权重。

项目不附带模型权重，也不会在安装时自动下载模型。

## 实测状态

已在一台 **Apple M4、16GB 统一内存的 Mac** 上完成真实权重端到端验证：

- 分辨率：640×384；
- 视频：124 帧、24 fps、5.167 秒；
- 推理：16 个 DiT step；
- 音频：AAC、32 kHz、双声道；
- 正常连续运行时间：约 50–52 分钟；
- 支持每步保存 latent，中断后从最近检查点恢复；
- 最终 MP4 已使用 `ffprobe` 验证帧数、帧率、分辨率、时长和音轨。

这是一项特定硬件上的实测结果，不保证其他 Mac、系统版本、后台负载或提示词获得相同耗时
和画质。更高分辨率、更长视频以及其他机型仍属于实验范围。

## 工作原理

- 逐层流式读取 Qwen3-VL 文字编码器；
- 一次性预计算 AdaLN 表，避免每个采样步重复加载对应权重；
- 每个采样步依次加载 50 个 DiT block；
- 注意力仅分块 Query，同时保留完整 K/V，维持全局画面关系；
- 每步原子保存 latent 检查点；
- DiT 释放后再分别加载 Video VAE 和 Audio VAE；
- 最后通过 `ffmpeg` 封装带声音 MP4。

这种方案以增加模型读取量和生成时间为代价，换取在 16GB 统一内存上运行大模型的可能性。

## 系统要求

- Apple Silicon Mac；
- 推荐 16GB 或更多统一内存；
- macOS；
- Python 3.11 或更高版本；
- `ffmpeg`；
- 不需要安装 ComfyUI；
- 下载完整视频和音频模型约需 37.6 GiB；
- 建议模型所在磁盘至少有 60 GiB 可用空间。

通过 Homebrew 安装基础依赖：

```bash
brew install python@3.11 ffmpeg
```

## 安装

```bash
git clone https://github.com/AIXF666/minimax-h3-stream-mac.git
cd minimax-h3-stream-mac
./scripts/install.command
```

安装只会创建本地 Python 虚拟环境，不会下载模型。

也可以手动安装：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
```

## 检查环境

```bash
.venv/bin/h3stream doctor --model-dir models
.venv/bin/h3stream plan --width 640 --height 384 --seconds 5 --steps 16 --audio
```

`doctor` 会检查 Mac、Apple Silicon、内存、磁盘空间、MLX 和 `ffmpeg`。模型尚未下载时，
相关检查显示缺失是正常的。

## 模型许可与下载

下载前请完整阅读仓库中的 [`MINIMAX_H3_LICENSE`](MINIMAX_H3_LICENSE)。MiniMax H3 模型
并非采用 MIT；它受 **MiniMax H3 Community License Agreement** 约束，其中包含地域、用途、
分发和商业使用条款。请根据所在地和实际用途自行判断是否获得授权。本说明不是法律意见。

确认接受模型许可证后运行：

```bash
.venv/bin/h3stream manifest --audio
.venv/bin/h3stream download \
  --model-dir models \
  --audio \
  --accept-model-license
```

### 模型下载后放在哪里

`--model-dir` 就是模型保存目录。如果在项目根目录运行上面的命令，文件会保存到：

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
└── MODIFICATIONS.md
```

本地 `models/` 已被 Git 忽略，正常提交不会把这些模型上传到 GitHub。

如果要把37.6 GiB模型放到外置SSD，请使用绝对路径：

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

以后运行 `doctor`、`verify` 和 `generate` 时必须使用同一个 `--model-dir`。例如：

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

下载器固定上游 revision、文件大小和 SHA-256，并支持 `.part`、HTTP Range、重试与断点续传。
下载中断后重复同一条命令即可继续。

下载完成后验证：

```bash
.venv/bin/h3stream verify --model-dir models --audio --sha256
```

## 需要安装 ComfyUI 吗

不需要。MiniMax H3 Stream Mac 是独立的 Python、MLX 和 `ffmpeg` 命令行工具。安装、下载
模型、生成视频、检查点恢复、音频解码和MP4封装都不需要 ComfyUI、自定义节点或工作流。

安装 ComfyUI 不会让这条命令行生成路径变快。电脑上原有的 ComfyUI 可以继续保留，本项目
不会读取或修改它的配置。如果以后要在 ComfyUI 节点图中使用本工具，需要另外开发自定义
节点适配层。

## 生成视频

以下命令对应已经完成实测的规格：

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

`--seconds 5` 会按照模型时间结构生成 124 帧，即在 24 fps 下约 5.17 秒。运行目录会保存：

- `state.json`：当前阶段与已完成步数；
- `text_condition.npz`：提示词编码缓存；
- `latents-step-XXXX.npz`：逐步恢复点；
- 最终 MP4。

命令意外停止后，以完全相同的参数重新运行即可从最新检查点恢复。若想强制从头开始，使用
新的 `--run-dir`，或显式加入 `--no-resume`。

## 性能说明

在上述 M4 16GB 实测中，每个 DiT step 约需 2 分 54 秒，16 步推理约 46 分钟；提示词编码、
初始化、视频和音频解码及封装后，正常总时间约 50–52 分钟。

低内存流式方案每步需要重新读取 DiT core，因此一次16步推理的逻辑模型读取量约 180 GB
（约168 GiB）。读取量不等于 SSD 写入量；一次运行写入的恢复检查点约 50 MiB。

## 已知限制

- 仅面向 Apple Silicon 和 MLX；
- 当前主要验证规格为 640×384、124 帧和16步；
- 画质、运动一致性和音频内容仍受模型、提示词和随机种子影响；
- 全局注意力无法像 CNN 一样把互不相关的小块独立生成；
- 16GB 机器运行时应关闭其他高内存应用，并避免系统进入睡眠；
- 模型许可证限制独立于本工具的 MIT 许可证。

## 开发与测试

```bash
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

详细验证项目见 [`VALIDATION.zh-CN.md`](VALIDATION.zh-CN.md)，版本说明见
[`RELEASE_NOTES.zh-CN.md`](RELEASE_NOTES.zh-CN.md)，贡献方式见
[`CONTRIBUTING.zh-CN.md`](CONTRIBUTING.zh-CN.md)。

## 许可证

本工具代码采用 [MIT License](LICENSE)：

```text
Copyright (c) 2026 AI小风
```

`src/minimax_h3_mlx/` 衍生自 PipeNetwork 的 Apache-2.0 实现，详见
[`PIPE_NETWORK_LICENSE`](PIPE_NETWORK_LICENSE) 和
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

MiniMax H3 权重及其量化衍生物继续受 MiniMax H3 Community License Agreement 约束，
详见 [`MINIMAX_H3_LICENSE`](MINIMAX_H3_LICENSE)、
[`MINIMAX_H3_NOTICE`](MINIMAX_H3_NOTICE) 和
[`MINIMAX_H3_QUANT_MODIFICATIONS.md`](MINIMAX_H3_QUANT_MODIFICATIONS.md)。
