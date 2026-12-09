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

## 快速开始（全新机器）

```bash
git clone https://github.com/xmx0632/minimax-h3-stream-mac.git && cd minimax-h3-stream-mac
scripts/install.command                                   # 建虚拟环境 + 可编辑安装
# 网络正常：
zsh scripts/setup_models.sh                               # 一键拉齐：37.6 GiB 固定模型集 + 全部
# 国内镜像（同时转发给 huggingface-cli/hf 与本工具的固定集下载器——后者读取
# HUGGING_FACE_BASE_URL）：
#   HF_ENDPOINT=https://hf-mirror.com zsh scripts/setup_models.sh
# （setup_models.sh 拉齐 37.6 GiB 固定模型集 + 全部派生条件生成产物，合计约 94 GiB；
#   幂等、断点续传，见脚本头部说明）
.venv/bin/h3stream doctor                                 # 环境自检
.venv/bin/h3stream generate --model-dir models --run-dir runs/demo \
  --output runs/demo/output.mp4 --prompt "..." --width 640 --height 384 \
  --steps 2 --seed 21 --audio --schedule piflow --dwd \
  --transformer models/pih3_transformer_mlx_q4.safetensors \
  --first-frame your-image.png --i-understand-experimental
```

`setup_models.sh` 把下面的来源表全部自动化（`SKIP_REF2VA=1` / `SKIP_FL2VA=1` /
`SKIP_TURBO=1` 可跳过对应部分；`MODEL_DIR` 可指到外置 SSD）。分场景可直接运行的样例脚本见 [`examples/`](examples/)。

**AI 智能体**：给 Codex / Claude Code 用的操作技能在 `skills/` 目录（环境搭建、各生成模式、输出验证三个 skill），由仓库根部的 `AGENTS.md` 索引，并为 Claude Code 镜像到 `.claude/skills/`。

各分辨率/方式的实测耗时与
内存占用见 [`BENCHMARKS.zh-CN.md`](BENCHMARKS.zh-CN.md)。

## 给 AI 的一段上手提示词

新机器上已装好 Claude Code 或 Codex 时，在空目录打开终端，把下面这段直接发给它——即可装好整个
运行环境并完成一次基本生成测试：

```text
克隆 https://github.com/xmx0632/minimax-h3-stream-mac.git 并搭建完整运行环境：先读根目录
AGENTS.md 和 skills/ 下的三个技能文档并照做。用 scripts/install.command 装虚拟环境；用
zsh scripts/setup_models.sh 拉齐全部模型（下载失败就改用
HF_ENDPOINT=https://hf-mirror.com zsh scripts/setup_models.sh）；用
.venv/bin/h3stream doctor 和 .venv/bin/h3stream verify --model-dir models --audio 验证。
最后跑基本生成测试：zsh examples/01-t2v-640.zsh（M1 Pro 约 8 分钟），用 ffprobe 检查产物
（640x384、约 5.17 秒、h264 + AAC），汇报耗时、日志里的 MLX 峰值内存和输出路径。
不要改动任何模型文件。
```

Claude Code 经 `CLAUDE.md` + `.claude/skills/` 识别，Codex 经 `AGENTS.md` 识别，两者都路由到
`skills/` 里同一套操作手册。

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
├── MODIFICATIONS.md
└── vision_tower.safetensors       1.2 GiB   （本地提取，见下）
```

**全新机器复现**：以下所有文件都有公开 HuggingFace 来源，不依赖任何未定位的本地文件。固定版本从
[ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit)
下载（修订 `9c92735`；`h3stream manifest --json` 列出每个文件的体积与 SHA-256）；派生文件来自另外
两个公开仓库与本仓库的两个脚本：

| `models/` 文件 | HuggingFace 来源 | 生成方式 |
|---|---|---|
| transformer / text_encoder / video_vae / audio_vae / tokenizer / `turbo_lora.safetensors` | [ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit) | `h3stream download` |
| `vision_tower.safetensors`（1.19 GB，SHA-256 `91945f8b…`） | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `scripts/extract_vision_tower.py`（BF16 `visual.*` 只读复制） |
| `pih3_transformer_mlx_q4.safetensors`（FL2VA 2 步基座） | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` + [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) → `pi_h3_2step_dwd_adapter_int8_convrot.safetensors` | `scripts/convert_pih3_pruned.py` |
| `pih3_ref2va_mlx_q4.safetensors`（12.65 GB，SHA-256 `e61da410…`） | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) → `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` + 同一 Lakonik 适配器 | `scripts/convert_pih3_pruned.py` |

`h3stream download --audio --accept-model-license` 之后的复现命令：

```bash
# 1. 视觉塔（--first-frame / --last-frame / --reference-image 需要）
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors --local-dir comfy-models
.venv/bin/python scripts/extract_vision_tower.py \
  --source comfy-models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --output models/vision_tower.safetensors

# 2. pi-H3 2 步基座（FL2VA 和/或 Ref2VA 分区）
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors --local-dir comfy-models
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_2step_dwd_adapter_int8_convrot.safetensors --local-dir comfy-models/loras
.venv/bin/python scripts/convert_pih3_pruned.py \
  --base comfy-models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --adapter comfy-models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --output models/pih3_ref2va_mlx_q4.safetensors
```

`turbo_lora_v4_600_ema.safetensors` 来自
[larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) →
`minimax_h3_turbo_v4_step600_ema.safetensors`，已按 SHA-256 核对（`5f3a626c…`，
779,849,816 字节，与本地副本逐字节一致）：

```bash
huggingface-cli download larryvrh/MiniMax-H3-Turbo-Lora \
  minimax_h3_turbo_v4_step600_ema.safetensors --local-dir .
mv minimax_h3_turbo_v4_step600_ema.safetensors models/turbo_lora_v4_600_ema.safetensors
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

## 图像与音频条件（FL2VA 关键帧 / Ref2VA 参考）

四个条件 flag（都不传即纯文生视频，输出与改造前逐字节一致）：

| 参数 | 模式 | 语义 |
|---|---|---|
| `--first-frame <图>` | FL2VA | 首帧锚定：拉伸铺画布，隐向量以 t=0.999 锚在第 0 隐帧 |
| `--last-frame <图>` | FL2VA | 尾帧锚定：与 `--first-frame` 组合（也可单用），按画布 cover-crop |
| `--reference-image <图>`（可重复） | Ref2VA | 内容参考图双通路：视觉塔进文本序列（`<Picture i>: ` 视觉块）+ VAE 隐向量条件行（ref_img 段、自身长宽比网格、t=0.999 钉住），锁主体/风格、不当视频帧 |
| `--reference-audio <音频>`（可重复） | Ref2VA | 音频参考：文本侧 `<Audio j>: ` 标签 + 干净立体声条件行（t=1.0）排在目标音频前 |

参考类（`--reference-*`）与关键帧类（`--first-frame`/`--last-frame`）暂互斥。

所有图像条件需要先提取视觉塔（从现役 ComfyUI 文本编码器只读复制 BF16 `visual.*` 子树，约 1.2 GB）：

```bash
.venv/bin/python scripts/extract_vision_tower.py \
  --source /path/to/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --output models/vision_tower.safetensors
```

示例（首尾帧 + 2 步 pi-H3 DWD + 音频）：

```bash
.venv/bin/h3stream generate \
  --model-dir models \
  --run-dir runs/firstlast-demo \
  --output runs/firstlast-demo/output.mp4 \
  --prompt "A modern desktop computer on a clean dark desk, cinematic lighting" \
  --first-frame first.png --last-frame last.png \
  --width 640 --height 384 --seconds 5 --steps 2 --seed 21 \
  --schedule piflow --dwd --transformer models/pih3_transformer_mlx_q4.safetensors \
  --audio \
  --i-understand-experimental
```

**ref2va 基座**：`models/pih3_ref2va_mlx_q4.safetensors`（12.65 GB，SHA-256 `e61da410…`）同为本地转换产物——用与 FL2VA 相同的 `scripts/convert_pih3_pruned.py`，把现役环境的 Ref2VA 剪枝基座（`minimax_h3_ref2va_pruned_int8_convrot.safetensors`，只读）与 pi-H3 2 步 DWD 适配器合并。参考条件行在 `--transformer` 指向它时才是按训练分布的行为。角色定妆建议用六段式提示词规范（subject_definitions → summary → retention_analysis → detailed_description → overall_soundscape → non_diegetic_music），台词写 `<d>[中文] 台词。</d>`；自由提示词也可用。

**token 预算**：每张条件图都会在提示词之外增加文本编码行——`(缩放后高/32) × (缩放后宽/32)` 个视觉 token，加一个很短的 `<Picture n>:` 标签（640×384 单图共 249 行）。所以 `--text-tokens` 默认是 `auto`：开跑前 CLI 先数清提示词和每张条件图，把预算定到下一个 64 的倍数，下限 256、上限 2048，连这个都不够就拒绝启动。只有想卡更严的上限时才传整数；`h3stream plan --model-dir models …` 会打印 `auto` 的判定结果。大尺寸参考图本身就可能超过 2048（一张 1672×941 的图占 1,511 行），这时同样拒绝启动，并在报错里给出每张图能保留的最大尺寸。I2V/参考运行分别缓存 `text_condition_i2v.npz` / `text_condition_refs.npz`，键值包含提示词**和**全部条件文件的字节。

**交叉验证脚本**：`scripts/verify_vision_reference.py`（ComfyUI venv 里跑 torch 参考）+ `scripts/compare_vision_port.py`（本 venv 对拍视觉塔，fp32 相对误差 ~2e-5）。

## 性能说明

16GB Mac 实测的分辨率阶梯（均为 2 步 pi-H3 + DWD + 音频、5.17 秒成片）：

| 画幅 | 方式 | 全程耗时 | MLX 峰值 |
|---|---|---|---|
| 640×384 | T2V / 关键帧 / 参考图 | 0.13–0.15h（8–9 分钟） | ~1.6 GiB |
| 864×480 | 参考图（ref2va 基座） | 0.28h（17 分钟） | 2.59 GiB |
| 1344×768 | T2V | 1.06h（64 分钟） | 3.36 GiB |
| 1344×768 | 参考图（ref2va 基座） | 1.11h（67 分钟） | 4.18 GiB |

单个 DiT step 在 640×384 约 2 分钟、864×480 约 8 分钟、1344×768 约 33 分钟——全局注意力随
packed 行数超线性增长，而条件机制本身只在前后处理加约 3 分钟。原版 16 步配置（640×384）
端到端仍约 50–52 分钟。

低内存流式方案每步需要重新读取 DiT core，因此一次16步推理的逻辑模型读取量约 180 GB
（约168 GiB）。读取量不等于 SSD 写入量；一次运行写入的恢复检查点约 50 MiB。

## 已知限制

- 仅面向 Apple Silicon 和 MLX；
- 验证过的分辨率范围为 640×384 至 1344×768（模型发布的 768 短边预算）。1344×768 下每条约
  65 分钟、每轮 swap 约增 200 MB（更低分辨率下 swap 无增量）；768P 相对 480P 的细节增益真实
  （归一化清晰度比 640×384 高 54%），但瞳孔级别的身份细节在 480P 仍会软化；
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
