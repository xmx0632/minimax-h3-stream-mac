"""Stage-isolated video and audio VAE loading for the final decode."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Any, Iterator

import numpy as np
from mlx.utils import tree_unflatten

from .mlx_store import MLXTensorStore, clear_mlx_cache


def _small_values(store: MLXTensorStore, *names: str) -> dict[str, tuple[float, ...]]:
    import mlx.core as mx

    mapped = store.load_group(names, evaluate=True)
    try:
        return {name: tuple(float(value) for value in np.array(mapped[name]).reshape(-1)) for name in names}
    finally:
        mapped.clear()
        del mapped
        clear_mlx_cache()


@contextmanager
def video_decoder_lease(path: str, *, config: Any | None = None) -> Iterator[Any]:
    """Load only the video decoder and post-quant convolution.

    The source safetensors stores 3-D convolution weights in PyTorch's
    channels-first layout. They are transposed one tensor at a time on the CPU
    stream before the model is exposed.
    """

    import mlx.core as mx
    from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig

    store = MLXTensorStore(path)
    stats = _small_values(store, "latents_mean", "latents_std")
    if config is None:
        config = VideoVAEConfig(latents_mean=stats["latents_mean"], latents_std=stats["latents_std"])
    else:
        config.latents_mean = stats["latents_mean"]
        config.latents_std = stats["latents_std"]
    model = VideoVAE(config)
    names = tuple(
        name
        for name in store.index
        if (name.startswith("decoder.") or name.startswith("post_quant_conv."))
        and name != "decoder.mask_token"
    )
    weights = store.load_group(names, evaluate=False)
    try:
        with mx.stream(mx.cpu):
            for name, value in tuple(weights.items()):
                if value.ndim == 5:
                    value = mx.contiguous(value.transpose(0, 2, 3, 4, 1))
                    mx.eval(value)
                    weights[name] = value
        mx.eval(*weights.values())
        model.update(tree_unflatten(list(weights.items())))
        yield model
    finally:
        del model
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


@contextmanager
def audio_decoder_lease(path: str, *, config: Any | None = None) -> Iterator[Any]:
    """Load only ``dec_in_proj`` and BigVGAN decoder, transforming conv axes."""

    import mlx.core as mx
    from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig

    store = MLXTensorStore(path)
    stats = _small_values(store, "latents_mean", "latents_std")
    if config is None:
        config = AudioVAEConfig(latents_mean=stats["latents_mean"], latents_std=stats["latents_std"])
    else:
        config.latents_mean = stats["latents_mean"]
        config.latents_std = stats["latents_std"]
    model = AudioVAE(config)
    names = tuple(
        name
        for name in store.index
        if (name.startswith("dec_in_proj.") or name.startswith("decoder.")) and not name.endswith(".filter")
    )
    weights = store.load_group(names, evaluate=False)
    try:
        with mx.stream(mx.cpu):
            for name, value in tuple(weights.items()):
                if name.endswith(".weight") and value.ndim == 3:
                    value = value.transpose(1, 2, 0) if ".ups." in name else value.transpose(0, 2, 1)
                    value = mx.contiguous(value)
                    mx.eval(value)
                    weights[name] = value
                elif name.endswith(".alpha") and value.ndim == 3:
                    value = mx.contiguous(value.transpose(0, 2, 1))
                    mx.eval(value)
                    weights[name] = value
        mx.eval(*weights.values())
        model.update(tree_unflatten(list(weights.items())))
        yield model
    finally:
        del model
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


def decode_video_rows(
    rows: Any,
    vae_path: str,
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> np.ndarray:
    import mlx.core as mx
    from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD, unpatchify_video_tokens

    with video_decoder_lease(vae_path) as vae:
        cfg = vae.config
        latents = unpatchify_video_tokens(
            rows, num_latent_frames, latent_height, latent_width, cfg.latent_channels, patch_size
        )
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        frames = np.array(vae.decode((latents * std + mean).astype(mx.float32)))
    pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    frames = np.clip(frames * pixel_std + pixel_mean, 0.0, 1.0)[0].transpose(1, 2, 3, 0)
    return (frames * 255.0 + 0.5).astype(np.uint8)


def decode_audio_rows(rows: Any, vae_path: str, *, num_audio_latents: int) -> tuple[np.ndarray, int]:
    import mlx.core as mx
    from minimax_h3_mlx.packing import unpack_audio_tokens

    with audio_decoder_lease(vae_path) as vae:
        cfg = vae.config
        latents = unpack_audio_tokens(rows, num_audio_latents)
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1)
        waveform = np.array(vae.decode((latents * std + mean).astype(mx.float32)))[:, 0, :]
        return waveform.astype(np.float32), cfg.sampling_rate


__all__ = [
    "audio_decoder_lease",
    "decode_audio_rows",
    "decode_video_rows",
    "video_decoder_lease",
]

