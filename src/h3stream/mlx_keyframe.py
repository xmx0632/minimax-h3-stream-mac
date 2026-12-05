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


__all__ = ["encode_keyframe_rows", "video_encoder_lease"]
