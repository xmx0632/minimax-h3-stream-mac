"""Conservative memory, disk and runtime estimates for one H3 request."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from .config import H3Request
from .manifest import format_bytes, total_download_size


GIB = 1024**3
HIDDEN = 5376
INNER = 7168
FFN = 14336
HEADS = 56
HEAD_DIM = 128
BLOCKS = 50
BF16_BYTES = 2


@dataclass(frozen=True, slots=True)
class PlanReport:
    request: H3Request
    model_bytes: int
    recommended_free_bytes: int
    estimated_tensor_peak_bytes: int
    estimated_process_peak_bytes: tuple[int, int]
    estimated_hours: tuple[float, float]
    core_compute_minutes: float
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "request": self.request.as_dict(),
            "model_bytes": self.model_bytes,
            "recommended_free_bytes": self.recommended_free_bytes,
            "estimated_tensor_peak_bytes": self.estimated_tensor_peak_bytes,
            "estimated_process_peak_bytes": list(self.estimated_process_peak_bytes),
            "estimated_hours": list(self.estimated_hours),
            "core_compute_minutes": self.core_compute_minutes,
            "warnings": list(self.warnings),
        }

    def render_text(self) -> str:
        r = self.request
        lo_mem, hi_mem = self.estimated_process_peak_bytes
        lo_h, hi_h = self.estimated_hours
        if hi_h < 1.0:
            runtime = f"{lo_h * 60:.0f}–{hi_h * 60:.0f} 分钟"
        else:
            runtime = f"{lo_h:.1f}–{hi_h:.1f} 小时"
        lines = [
            "H3 16GB 实验计划",
            f"视频: {r.width}x{r.height}, {r.frames} 帧 / {r.fps} fps = {r.duration_seconds:.2f} 秒",
            f"采样: {r.denoise_steps} 次 DiT 推理, seed={r.seed}, "
            f"音频解码={'开' if r.decode_audio else '关'}",
            f"序列: 视频 {r.video_tokens:,} + 音频 {r.audio_tokens:,} + 文字预算 {r.text_tokens_budget:,} = {r.packed_tokens:,} token",
            f"模型下载: {format_bytes(self.model_bytes)}；建议可用空间至少 {format_bytes(self.recommended_free_bytes)}",
            f"估计进程峰值: {format_bytes(lo_mem)}–{format_bytes(hi_mem)}",
            f"生成时间粗估: {runtime}（按本机实测校准，仍会随帧数和系统负载波动）",
        ]
        lines.extend(f"警告: {item}" for item in self.warnings)
        return "\n".join(lines)


def build_plan(request: H3Request, *, include_audio_weights: bool | None = None) -> PlanReport:
    if include_audio_weights is None:
        include_audio_weights = request.decode_audio
    model_bytes = total_download_size(include_optional=include_audio_weights)
    # Keep enough room for a resumable partial, run checkpoints, frame output and swap headroom.
    recommended_free = model_bytes + 20 * GIB

    s = request.packed_tokens
    hidden = s * HIDDEN * BF16_BYTES
    qkv = s * (3 * INNER) * BF16_BYTES
    fused_mlp = s * (2 * FFN) * BF16_BYTES
    attention_slice = HEADS * request.query_chunk * s * BF16_BYTES
    largest_dequantized_matrix = 294 * 1024**2
    tensor_peak = hidden + max(qkv, fused_mlp) + attention_slice + largest_dequantized_matrix

    # Allocator, mmap page cache, Python/MLX and temporary copies are not captured by tensor math.
    low_process = max(int(tensor_peak * 2.4), 5 * GIB)
    high_process = min(max(int(tensor_peak * 4.5), 8 * GIB), 13 * GIB)

    # Calibrated on this M4 after the QKV-layout repair: about 10.6 s/step at
    # 560 planned rows and 33.9 s/step at 2,114 rows.  Streaming 50 blocks has
    # an almost-linear cost over this range; retain a wide band for page cache,
    # thermal state and longer-sequence attention.
    core_seconds = request.denoise_steps * 0.016 * s
    lower_seconds = core_seconds * 0.75 + 45.0
    upper_seconds = core_seconds * 1.5 + 180.0
    if request.decode_audio:
        lower_seconds += 15.0
        upper_seconds += 90.0
    lower_hours = lower_seconds / 3600.0
    upper_hours = upper_seconds / 3600.0

    warnings: list[str] = [
        "低帧真实权重路径已跑通；更长序列仍属于实验范围，时间和峰值需保留余量。",
        "全局注意力不能把画面切成互不相关的小块；工具只切 Query，仍保留完整 K/V。",
    ]
    if request.width > 640 or request.height > 384:
        warnings.append("已验证基线为 640x384；更高分辨率的注意力成本会平方增长。")
    if request.decode_audio:
        warnings.append("音频会增加一个独立解码阶段；首轮 PoC 建议先关闭。")

    return PlanReport(
        request=request,
        model_bytes=model_bytes,
        recommended_free_bytes=recommended_free,
        estimated_tensor_peak_bytes=tensor_peak,
        estimated_process_peak_bytes=(low_process, high_process),
        estimated_hours=(round(lower_hours, 2), round(upper_hours, 2)),
        core_compute_minutes=round(core_seconds / 60.0, 1),
        warnings=tuple(warnings),
    )
