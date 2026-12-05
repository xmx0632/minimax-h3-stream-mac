"""Streaming keyframe encoding: the FL2VA conditioning rows, without the pipeline object.

Port of ``minimax_h3_mlx.pipeline.MiniMaxH3Pipeline._encode_keyframes`` onto the stage-lease
machinery: only the VAE's spatial ``encoder`` + ``quant_conv`` are resident, weights transposed
from the checkpoint's torch conv layout exactly like the decoder lease.

The two load-bearing reference details survive verbatim: the posterior is *sampled* under a
seed-42 generator independent of the request seed, and the sampled latent is rounded through
float16 before normalization — about 11 bits of every conditioning latent, without which the
released model's conditioning cannot be reproduced.
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Any, Iterator

import numpy as np
from mlx.utils import tree_unflatten

from .mlx_store import MLXTensorStore, clear_mlx_cache


@contextmanager
def video_encoder_lease(path: str, *, config: Any | None = None) -> Iterator[Any]:
    """Load only the spatial ``encoder`` and ``quant_conv`` of the video VAE."""

    import mlx.core as mx
    from minimax_h3_mlx.video_vae import VideoVAE, VideoVAEConfig

    store = MLXTensorStore(path)
    stats = store.load_group(("latents_mean", "latents_std"), evaluate=True)
    try:
        latents_mean = tuple(float(v) for v in np.array(stats["latents_mean"]).reshape(-1))
        latents_std = tuple(float(v) for v in np.array(stats["latents_std"]).reshape(-1))
    finally:
        stats.clear()
        del stats
    if config is None:
        config = VideoVAEConfig(latents_mean=latents_mean, latents_std=latents_std)
    else:
        config.latents_mean = latents_mean
        config.latents_std = latents_std
    model = VideoVAE(config)
    names = tuple(name for name in store.index if name.startswith(("encoder.", "quant_conv.")))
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


def encode_keyframe_rows(
    vae_path: str,
    images: list,
    height: int,
    width: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    *,
    vae_config: Any | None = None,
) -> Any:
    """Encode keyframes into packed conditioning rows, step by step as the reference does.

    The first keyframe is the geometry anchor and is *stretched* onto the canvas; any later one
    is cover-cropped onto it (``prepare_keyframe_image``). Returns the concatenated rows
    ``(sum_rows_per_frame, C * pt * ph * pw)``. ``vae_config`` overrides the checkpoint's
    architecture (tests build synthetic stores).
    """
    import mlx.core as mx
    from minimax_h3_mlx.packing import (
        KEYFRAME_ENCODE_SEED,
        PIXEL_MEAN,
        PIXEL_STD,
        patchify_video_latents,
        prepare_keyframe_image,
    )

    with video_encoder_lease(vae_path, config=vae_config) as vae:
        cfg = vae.config
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)

        mx.random.seed(KEYFRAME_ENCODE_SEED)
        rows = []
        for index, image in enumerate(images):
            prepared = prepare_keyframe_image(image, height, width, stretch=index == 0)
            pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            pixels = (pixels / 255.0 - pixel_mean) / pixel_std

            # (1, 3, 1, H, W) -> channels-last for the spatial encoder.
            moments = vae._encode_clip(mx.array(pixels).transpose(0, 2, 3, 4, 1))
            channels = cfg.latent_channels
            mean, logvar = moments[..., :channels], moments[..., channels:]
            logvar = mx.clip(logvar, -30.0, 20.0)
            std = mx.exp(0.5 * logvar)
            latent = mean + std * mx.random.normal(mean.shape)
            # -> (1, C, 1, H', W'), then the float16 round trip the reference relies on.
            latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
            normalized = (latent - latents_mean) / latents_std
            rows.append(patchify_video_latents(normalized, patch_size))
        result = mx.concatenate(rows)
        mx.eval(result)
        result = mx.stop_gradient(result)
        mx.eval(result)
    return result


@contextmanager
def audio_encoder_lease(path: str, *, config: Any | None = None) -> Iterator[Any]:
    """Load the audio VAE's encode side: ``encoder`` + ``pre_block`` + ``mean_proj``.

    The MiniMax-H3 reference pipeline only ever decodes audio, so this lease exists for Ref2VA
    reference audio. Conv-axis transposes mirror the decoder lease's rules.
    """

    import mlx.core as mx
    from minimax_h3_mlx.audio_vae import AudioVAE, AudioVAEConfig

    store = MLXTensorStore(path)
    stats = store.load_group(("latents_mean", "latents_std"), evaluate=True)
    try:
        latents_mean = tuple(float(v) for v in np.array(stats["latents_mean"]).reshape(-1))
        latents_std = tuple(float(v) for v in np.array(stats["latents_std"]).reshape(-1))
    finally:
        stats.clear()
        del stats
    if config is None:
        config = AudioVAEConfig(latents_mean=latents_mean, latents_std=latents_std)
    else:
        config.latents_mean = latents_mean
        config.latents_std = latents_std
    model = AudioVAE(config)
    names = tuple(
        name
        for name in store.index
        if name.startswith(("encoder.", "pre_block.", "mean_proj."))
    )
    weights = store.load_group(names, evaluate=False)
    try:
        with mx.stream(mx.cpu):
            for name, value in tuple(weights.items()):
                if name.endswith(".weight") and value.ndim == 3:
                    value = value.transpose(0, 2, 1)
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


def load_reference_waveform(path: str, *, sample_rate: int = 32000) -> np.ndarray:
    """Decode an audio file to stereo float32 in [-1, 1] at the audio VAE's rate."""
    import subprocess

    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "2", "-ar", str(sample_rate),
         "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    stereo = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T  # (2, samples)
    return np.ascontiguousarray(stereo)


def encode_reference_audio_rows(vae_path: str, waveform: np.ndarray) -> Any:
    """Ref2VA reference audio -> packed, normalized, **clean** stereo rows.

    The reference pins its rows at timestep 1.0 with no noise augmentation (the serving
    implementation's ``audio_cond_noise_aug`` default), so unlike keyframes there is no posterior
    sampling and no seeded draw anywhere on this path. Returns ``(2 * latents, 32)`` rows in the
    channel-major order the packed layout expects.
    """
    import mlx.core as mx

    with audio_encoder_lease(vae_path) as vae:
        cfg = vae.config
        sample = mx.array(waveform[:, None, :])  # (2, 1, samples): stereo as a batch of 2 mono items
        mean, _logs = vae.encode(sample)  # (2, 32, T) posterior mean
        latent = mean.astype(mx.float32)
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1)
        normalized = (latent - latents_mean) / latents_std
        # (2, 32, T) -> channel-major rows [ch0 t0..T-1, ch1 t0..T-1] of 32
        rows = normalized.transpose(0, 2, 1).reshape(-1, cfg.latent_channels)
        mx.eval(rows)
        rows = mx.stop_gradient(rows)
        mx.eval(rows)
    return rows




def encode_reference_image_rows(
    vae_path: str,
    images: list,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    *,
    vae_config: Any | None = None,
):
    """Ref2VA reference images -> packed, normalized latent rows **at each image's own size**.

    Unlike keyframes (which stretch onto the target canvas), a reference keeps its own aspect:
    it is resized to its own ``smart_resize`` multiple of 32 and spatially encoded there, so its
    rows land on its own latent grid. Posterior sampling (seed 42, the same stream convention as
    keyframes) and the float16 round trip are shared with :func:`encode_keyframe_rows`. The
    caller mixes in the ``visual_cond_noise_aug`` level (0.999) afterwards, per condition, off
    the request seed.

    Returns ``(rows, grids)`` with one ``(latent_h, latent_w)`` grid per image.
    """
    import mlx.core as mx
    from minimax_h3_mlx.packing import (
        KEYFRAME_ENCODE_SEED,
        PIXEL_MEAN,
        PIXEL_STD,
        patchify_video_latents,
    )

    from .mlx_vision_stream import smart_resize

    with video_encoder_lease(vae_path, config=vae_config) as vae:
        cfg = vae.config
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)

        mx.random.seed(KEYFRAME_ENCODE_SEED)
        rows = []
        grids = []
        for image in images:
            h_bar, w_bar = smart_resize(image.height, image.width)
            prepared = image.convert("RGB")
            if prepared.size != (w_bar, h_bar):
                from PIL import Image as _Image

                prepared = prepared.resize((w_bar, h_bar), _Image.Resampling.LANCZOS)
            pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            pixels = (pixels / 255.0 - pixel_mean) / pixel_std
            moments = vae._encode_clip(mx.array(pixels).transpose(0, 2, 3, 4, 1))
            channels = cfg.latent_channels
            mean, logvar = moments[..., :channels], moments[..., channels:]
            logvar = mx.clip(logvar, -30.0, 20.0)
            latent = mean + mx.exp(0.5 * logvar) * mx.random.normal(mean.shape)
            latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
            normalized = (latent - latents_mean) / latents_std
            rows.append(patchify_video_latents(normalized, patch_size))
            grids.append((h_bar // 16, w_bar // 16))
        result = mx.concatenate(rows)
        mx.eval(result)
        result = mx.stop_gradient(result)
        mx.eval(result)
    return result, tuple(grids)

__all__ = ["audio_encoder_lease", "encode_keyframe_rows", "encode_reference_audio_rows",
           "encode_reference_image_rows", "load_reference_waveform", "video_encoder_lease"]
