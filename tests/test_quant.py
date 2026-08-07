from __future__ import annotations

import pytest
import torch

from h3stream.quant import (
    QuantizationError,
    UnsupportedQuantizationLayoutError,
    apply_awq_pre_quant_scale,
    dequantize_fp8_scaled,
    dequantize_nvfp4_awq,
    unpack_nvfp4_e2m1,
)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="this PyTorch build has no float8_e4m3fn dtype",
)
def test_fp8_scaled_reference_decodes_on_cpu() -> None:
    source = torch.tensor([[0.5, -1.0], [2.0, 0.0]], dtype=torch.float32)
    quantized = source.to(torch.float8_e4m3fn)

    actual = dequantize_fp8_scaled(quantized, torch.tensor(0.25))
    expected = quantized.to(torch.bfloat16) * torch.tensor(0.25, dtype=torch.bfloat16)

    assert actual.device.type == "cpu"
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="this PyTorch build has no float8_e4m3fn dtype",
)
def test_fp8_scaled_rejects_non_scalar_scale() -> None:
    quantized = torch.ones(2, dtype=torch.float32).to(torch.float8_e4m3fn)
    with pytest.raises(QuantizationError, match="exactly one"):
        dequantize_fp8_scaled(quantized, torch.ones(2))


def test_unpack_nvfp4_high_nibble_first() -> None:
    packed = torch.tensor([[0x17, 0x9E]], dtype=torch.uint8)
    actual = unpack_nvfp4_e2m1(packed, output_dtype=torch.float32)
    expected = torch.tensor([[0.5, 6.0, -0.5, -4.0]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unpack_nvfp4_low_nibble_first_and_crop() -> None:
    packed = torch.tensor([[0x17, 0x9E]], dtype=torch.uint8)
    actual = unpack_nvfp4_e2m1(
        packed,
        high_nibble_first=False,
        original_cols=3,
        output_dtype=torch.float32,
    )
    expected = torch.tensor([[6.0, 0.5, -4.0]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_nvfp4_awq_row_major_reference() -> None:
    # Code 2 is +1.0.  Each row is one 16-value block.
    packed = torch.full((2, 8), 0x22, dtype=torch.uint8)
    block_scales = torch.tensor([[0.5], [1.5]], dtype=torch.float32)

    actual = dequantize_nvfp4_awq(
        packed,
        block_scales,
        global_scale=torch.tensor(2.0),
        output_dtype=torch.float32,
    )

    assert actual.shape == (2, 16)
    torch.testing.assert_close(actual[0], torch.ones(16), rtol=0, atol=0)
    torch.testing.assert_close(actual[1], torch.full((16,), 3.0), rtol=0, atol=0)


def test_nvfp4_awq_rejects_official_swizzled_scale_layout() -> None:
    packed = torch.zeros((1, 8), dtype=torch.uint8)
    scales = torch.ones((1, 1), dtype=torch.float32)
    with pytest.raises(UnsupportedQuantizationLayoutError, match="unswizzle"):
        dequantize_nvfp4_awq(
            packed,
            scales,
            1.0,
            scale_layout="cublas_swizzled",
        )


def test_nvfp4_awq_validates_block_scale_shape() -> None:
    packed = torch.zeros((2, 8), dtype=torch.uint8)
    with pytest.raises(QuantizationError, match="block_scales must have shape"):
        dequantize_nvfp4_awq(packed, torch.ones((1, 1)), 1.0)


def test_awq_pre_quant_scale_matches_last_dimension() -> None:
    activations = torch.tensor([[1.0, 2.0, 3.0]])
    actual = apply_awq_pre_quant_scale(activations, torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0, 12.0]]))

    with pytest.raises(QuantizationError, match="matching"):
        apply_awq_pre_quant_scale(activations, torch.ones(2))


@pytest.mark.skipif(
    not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
        and hasattr(torch, "float8_e4m3fn")
    ),
    reason="MPS and FP8 dtype are required",
)
def test_fp8_reference_can_transfer_decoded_weight_to_mps() -> None:
    quantized = torch.tensor([0.5, -1.0], dtype=torch.float32).to(torch.float8_e4m3fn)
    actual = dequantize_fp8_scaled(quantized, 2.0, output_device="mps")
    torch.mps.synchronize()
    assert actual.device.type == "mps"
    torch.testing.assert_close(
        actual.cpu(),
        torch.tensor([1.0, -2.0], dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
