"""The streaming keyframe encoder against a synthetic tiny video VAE."""

from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx.nn")
pytest.importorskip("PIL")

from mlx.utils import tree_flatten

from h3stream.mlx_keyframe import encode_keyframe_rows, video_encoder_lease
from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD, patchify_video_latents


def _tiny_vae():
    from minimax_h3_mlx.video_vae import VideoVAE

    return VideoVAE(_tiny_config())


@pytest.fixture(scope="module")
def vae_store(tmp_path_factory: Path) -> Path:
    model = _tiny_vae()
    mx.eval(model.parameters())
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        if name.startswith(("encoder.", "quant_conv.")):
            if value.ndim == 5:
                # store the conv weight in the checkpoint's torch layout (out, in, d, h, w)
                value = value.transpose(0, 4, 1, 2, 3)
            weights[name] = value
    # the released checkpoint carries the normalization stats as top-level tensors
    weights["latents_mean"] = mx.array(np.array(model.config.latents_mean, np.float32))
    weights["latents_std"] = mx.array(np.array(model.config.latents_std, np.float32))
    path = tmp_path_factory.mktemp("vae") / "video_vae.safetensors"
    mx.save_safetensors(str(path), weights)
    del model, weights
    return path


def _tiny_config():
    from minimax_h3_mlx.video_vae import VideoVAEConfig

    return VideoVAEConfig(
        block_out_channels=(16, 16, 32, 32, 64, 64),
        norm_num_groups=8,
        latent_channels=4,
        latents_mean=(0.1, 0.2, 0.3, 0.4),
        latents_std=(1.1, 1.2, 1.3, 1.4),
        decoder_num_layers=2,
        decoder_num_attention_heads=4,
        decoder_attention_head_dim=8,
    )


def _image(seed: int):
    from PIL import Image

    rng = np.random.default_rng(seed)
    array = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    return Image.fromarray(array)


def test_keyframe_rows_shape_determinism_and_sensitivity(vae_store: Path):
    config = _tiny_config()
    rows_a = encode_keyframe_rows(str(vae_store), [_image(1)], 64, 64, (1, 2, 2), vae_config=config)
    rows_b = encode_keyframe_rows(str(vae_store), [_image(1)], 64, 64, (1, 2, 2), vae_config=config)
    rows_c = encode_keyframe_rows(str(vae_store), [_image(2)], 64, 64, (1, 2, 2), vae_config=config)
    # 64x64 -> 4x4 latents -> 2x2 patches of (4 channels, 1, 2, 2)
    assert rows_a.shape == (4, 16)
    assert np.array_equal(np.array(rows_a), np.array(rows_b))
    assert not np.array_equal(np.array(rows_a), np.array(rows_c))


def test_keyframe_rows_match_inline_reference(vae_store: Path):
    """The lease/transpose path computes what the pipeline's in-memory steps compute."""
    image = _image(7)
    prepared = image.resize((64, 64), Image.Resampling.LANCZOS) if image.size != (64, 64) else image
    pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
    pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    pixels = (pixels / 255.0 - pixel_mean) / pixel_std

    with video_encoder_lease(str(vae_store), config=_tiny_config()) as vae:
        cfg = vae.config
        mean_arr = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        std_arr = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        mx.random.seed(42)
        moments = vae._encode_clip(mx.array(pixels).transpose(0, 2, 3, 4, 1))
        channels = cfg.latent_channels
        mean, logvar = moments[..., :channels], moments[..., channels:]
        logvar = mx.clip(logvar, -30.0, 20.0)
        latent = mean + mx.exp(0.5 * logvar) * mx.random.normal(mean.shape)
        latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
        expected = patchify_video_latents((latent - mean_arr) / std_arr, (1, 2, 2))
        mx.eval(expected)

    actual = encode_keyframe_rows(str(vae_store), [image], 64, 64, (1, 2, 2), vae_config=_tiny_config())
    np.testing.assert_array_equal(np.array(actual), np.array(expected))


def test_encoder_lease_selects_encoder_and_quant_only(vae_store: Path):
    from h3stream.mlx_store import MLXTensorStore

    index = MLXTensorStore(vae_store).index
    assert all(name.startswith(("encoder.", "quant_conv.", "latents_")) for name in index)
    assert any(name.startswith("encoder.") for name in index)
    assert "quant_conv.weight" in index
