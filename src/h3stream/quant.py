"""Reference dequantization helpers for the first H3 streaming prototype.

These functions prioritize explicit validation and numerical transparency over
speed.  They are intended to validate real checkpoint tensors on CPU before a
Metal-specific fused implementation is attempted.
"""

from __future__ import annotations

from typing import Any

import torch


class QuantizationError(ValueError):
    """Raised when quantized data or its metadata is inconsistent."""


class UnsupportedQuantizationLayoutError(NotImplementedError):
    """Raised for a known checkpoint layout that this reference path cannot decode."""


_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)

_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value


def _require_cpu(tensor: torch.Tensor, name: str) -> None:
    if tensor.device.type != "cpu":
        raise QuantizationError(
            f"{name} must be on CPU for the reference dequantizer; got {tensor.device}"
        )


def _require_output_dtype(dtype: torch.dtype) -> None:
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise QuantizationError(
            "output dtype must be torch.bfloat16, torch.float16, or torch.float32"
        )


def _scalar_scale(scale: torch.Tensor | float, *, device: torch.device) -> torch.Tensor:
    if isinstance(scale, torch.Tensor):
        result = scale.to(device=device, dtype=torch.float32)
    else:
        try:
            result = torch.tensor(scale, device=device, dtype=torch.float32)
        except (TypeError, ValueError) as exc:
            raise QuantizationError("scale must be a numeric scalar") from exc
    if result.numel() != 1:
        raise QuantizationError(f"scale must contain exactly one value, got shape {tuple(result.shape)}")
    if not bool(torch.isfinite(result).all().item()):
        raise QuantizationError("scale must be finite")
    return result.reshape(())


def fp8_scaled_to_bf16(
    qweight: torch.Tensor,
    scale: torch.Tensor | float,
    *,
    output_device: str | torch.device | None = None,
) -> torch.Tensor:
    """Reference decode for Comfy's tensor-wise scaled FP8 weights.

    The checkpoint equation is ``bf16_weight = fp8_weight * weight_scale``.
    Conversion intentionally happens before an optional MPS transfer because
    MPS does not accept FP8 tensors.
    """

    qweight = _require_tensor(qweight, "qweight")
    _require_cpu(qweight, "qweight")
    if not _FP8_DTYPES or qweight.dtype not in _FP8_DTYPES:
        allowed = ", ".join(str(dtype) for dtype in _FP8_DTYPES) or "no FP8 dtype in this PyTorch"
        raise QuantizationError(f"qweight must use a supported FP8 dtype ({allowed}); got {qweight.dtype}")

    scalar = _scalar_scale(scale, device=qweight.device)
    decoded = qweight.to(torch.bfloat16) * scalar.to(torch.bfloat16)
    if output_device is not None:
        decoded = decoded.to(output_device)
    return decoded


def dequantize_fp8_scaled(
    qweight: torch.Tensor,
    scale: torch.Tensor | float,
    *,
    output_device: str | torch.device | None = None,
) -> torch.Tensor:
    """Alias with a verb-first name for weight-loader call sites."""

    return fp8_scaled_to_bf16(qweight, scale, output_device=output_device)


def unpack_nvfp4_e2m1(
    packed: torch.Tensor,
    *,
    high_nibble_first: bool = True,
    original_cols: int | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack two NVIDIA E2M1 FP4 values from each uint8.

    This operation only decodes the FP4 code points.  It does not apply the
    per-16-value block scales or the global ``weight_scale_2``.
    """

    packed = _require_tensor(packed, "packed")
    _require_cpu(packed, "packed")
    _require_output_dtype(output_dtype)
    if packed.dtype != torch.uint8:
        raise QuantizationError(f"packed NVFP4 data must be torch.uint8; got {packed.dtype}")
    if packed.ndim != 2:
        raise QuantizationError(f"packed NVFP4 weight must be 2-D; got {packed.ndim}-D")
    if not isinstance(high_nibble_first, bool):
        raise QuantizationError("high_nibble_first must be a bool")

    storage_cols = packed.shape[1] * 2
    if original_cols is None:
        original_cols = storage_cols
    if (
        not isinstance(original_cols, int)
        or isinstance(original_cols, bool)
        or original_cols < 0
        or original_cols > storage_cols
    ):
        raise QuantizationError(
            f"original_cols must be between 0 and {storage_cols}; got {original_cols!r}"
        )

    low = packed & 0x0F
    high = packed >> 4
    first, second = (high, low) if high_nibble_first else (low, high)
    codes = torch.stack((first, second), dim=-1).reshape(packed.shape[0], storage_cols)
    lut = torch.tensor(_E2M1_VALUES, dtype=output_dtype, device=packed.device)
    return lut[codes.to(torch.long)][:, :original_cols]


# Concise alias used by callers that already know the encoding is E2M1.
unpack_nvfp4 = unpack_nvfp4_e2m1


def dequantize_nvfp4_awq(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor | float,
    *,
    original_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    scale_layout: str = "row_major",
    high_nibble_first: bool = True,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode an NVFP4 AWQ weight whose block scales are already row-major.

    Official H3 NVFP4 files store ``weight_scale`` in a cuBLAS swizzled layout.
    That permutation must be reversed before calling this reference function.
    Passing ``scale_layout='cublas_swizzled'`` therefore fails explicitly rather
    than silently producing corrupt weights.
    """

    packed = _require_tensor(packed, "packed")
    block_scales = _require_tensor(block_scales, "block_scales")
    _require_cpu(packed, "packed")
    _require_cpu(block_scales, "block_scales")
    _require_output_dtype(output_dtype)
    if packed.dtype != torch.uint8:
        raise QuantizationError(f"packed NVFP4 data must be torch.uint8; got {packed.dtype}")
    if packed.ndim != 2:
        raise QuantizationError("packed NVFP4 weight must be 2-D")

    normalized_layout = scale_layout.lower().replace("-", "_")
    if normalized_layout in {
        "cublas",
        "cublas_swizzled",
        "swizzled",
        "swizzle_32_4_4",
    }:
        raise UnsupportedQuantizationLayoutError(
            "cuBLAS-swizzled NVFP4 block scales are not decoded by this reference path; "
            "unswizzle them with the Comfy Kitchen from_blocked permutation first"
        )
    if normalized_layout not in {"row_major", "linear"}:
        raise UnsupportedQuantizationLayoutError(
            f"unsupported NVFP4 block-scale layout: {scale_layout!r}"
        )
    if block_size != 16:
        raise UnsupportedQuantizationLayoutError(
            f"only NVIDIA NVFP4 block_size=16 is supported; got {block_size}"
        )

    storage_rows, packed_cols = packed.shape
    storage_cols = packed_cols * 2
    if storage_cols % block_size:
        raise QuantizationError(
            f"unpacked storage width {storage_cols} is not divisible by block size {block_size}"
        )

    if original_shape is None:
        original_shape = (storage_rows, storage_cols)
    if (
        not isinstance(original_shape, tuple)
        or len(original_shape) != 2
        or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0
            for dim in original_shape
        )
    ):
        raise QuantizationError("original_shape must be a two-integer tuple")
    original_rows, original_cols = original_shape
    if original_rows > storage_rows or original_cols > storage_cols:
        raise QuantizationError(
            f"original_shape {original_shape} exceeds packed storage {(storage_rows, storage_cols)}"
        )

    expected_scale_shape = (storage_rows, storage_cols // block_size)
    if tuple(block_scales.shape) != expected_scale_shape:
        raise QuantizationError(
            f"row-major block_scales must have shape {expected_scale_shape}; "
            f"got {tuple(block_scales.shape)}"
        )
    if not block_scales.dtype.is_floating_point:
        raise QuantizationError("block_scales must use a floating-point dtype")
    if not bool(torch.isfinite(block_scales.to(torch.float32)).all().item()):
        raise QuantizationError("block_scales must be finite")

    scalar = _scalar_scale(global_scale, device=packed.device)
    values = unpack_nvfp4_e2m1(
        packed,
        high_nibble_first=high_nibble_first,
        output_dtype=output_dtype,
    )
    values = values.reshape(storage_rows, storage_cols // block_size, block_size)
    total_scale = block_scales.to(output_dtype) * scalar.to(output_dtype)
    decoded = (values * total_scale.unsqueeze(-1)).reshape(storage_rows, storage_cols)
    return decoded[:original_rows, :original_cols]


def apply_awq_pre_quant_scale(
    activations: torch.Tensor,
    pre_quant_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply ModelOpt AWQ's input smoothing vector before a linear layer."""

    activations = _require_tensor(activations, "activations")
    pre_quant_scale = _require_tensor(pre_quant_scale, "pre_quant_scale")
    if activations.ndim == 0:
        raise QuantizationError("activations must have a feature dimension")
    if pre_quant_scale.ndim != 1 or pre_quant_scale.numel() != activations.shape[-1]:
        raise QuantizationError(
            "pre_quant_scale must be a vector matching activations.shape[-1]"
        )
    if not pre_quant_scale.dtype.is_floating_point:
        raise QuantizationError("pre_quant_scale must use a floating-point dtype")
    scale = pre_quant_scale.to(device=activations.device, dtype=activations.dtype)
    return activations * scale


__all__ = [
    "QuantizationError",
    "UnsupportedQuantizationLayoutError",
    "apply_awq_pre_quant_scale",
    "dequantize_fp8_scaled",
    "dequantize_nvfp4_awq",
    "fp8_scaled_to_bf16",
    "unpack_nvfp4",
    "unpack_nvfp4_e2m1",
]
