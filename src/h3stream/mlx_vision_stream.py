"""First-frame (FL2VA) conditioning for the streamed Qwen3-VL text encoder.

The T2V runner feeds the conditioner raw prompt tokens and 1-D RoPE. FL2VA additionally splices
a vision block into the token stream and needs three things the text-only path does not:

* the **vision tower** (``minimax_h3_mlx.vision``) turning pixels into per-merged-patch
  embeddings plus three deepstack features;
* Qwen3-VL's **3-D M-RoPE**: a ``(t, h, w)`` position per token (``get_rope_index`` upstream)
  turned into interleaved cos/sin tables with the ``[24, 20, 20]`` frequency split;
* **deepstack injection**: the three features are added at image positions after language
  layers 0, 1 and 2.

Image preprocessing follows the serving environment's own Qwen3-VL semantics rather than
``transformers`` (which this venv does not install): ``smart_resize`` to a multiple of
``patch * merge`` with the 3136..12_845_056 pixel budget, a float-domain bilinear resize
matching ``F.interpolate(..., align_corners=False)`` (no antialias), rescale to [0, 1] and
normalization with mean/std 0.5 — the constants and the reference implementations live in
``comfy/text_encoders/qwen_vl.py`` and ``comfy/text_encoders/qwen3vl.py``
(``process_qwen2vl_images`` with ``image_mean=image_std=[0.5, 0.5, 0.5]``).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .mlx_store import MLXTensorStore, clear_mlx_cache
from .mlx_text_stream import TextConfig, embed_token_ids, encode_token_ids, tokenize_prompt

# Qwen3-VL special tokens (ids fixed by the released tokenizer; see tokenizer_config.json).
VISION_START_TOKEN = 151652
VISION_END_TOKEN = 151653
IMAGE_PAD_TOKEN = 151655

# comfy/text_encoders/qwen_vl.py `process_qwen2vl_images` defaults.
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
MIN_PIXELS = 3136
MAX_PIXELS = 12845056

PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2

# Qwen3-VL text-side M-RoPE: theta 5e6 (comfy Qwen3VL_32BConfig / this repo's config.json) and
# the interleaved [24, 20, 20] frequency split (upstream `mrope_section` default).
MROPE_SECTION = (24, 20, 20)


@dataclass(frozen=True, slots=True)
class ImageRequest:
    """One preprocessed image: flattened patches and its (t, h, w) patch grid."""

    patches: np.ndarray  # (t*h*w, 3 * temporal * patch * patch) float32
    grid_thw: tuple[int, int, int]

    @property
    def merged_tokens(self) -> int:
        t, h, w = self.grid_thw
        return t * (h // MERGE_SIZE) * (w // MERGE_SIZE)


def smart_resize(height: int, width: int, factor: int = PATCH_SIZE * MERGE_SIZE,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """The Qwen2-VL/Qwen3-VL processor's target size (comfy ``qwen_vl.smart_resize``)."""
    import math

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _bilinear_resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """float-domain bilinear resize equal to ``F.interpolate(..., mode="bilinear",
    align_corners=False, antialias=False)`` on an ``(H, W, C)`` float32 array.

    Torch maps output pixel ``j`` to source ``(j + 0.5) * scale - 0.5`` (area sampling, no
    half-pixel symmetry) and blends the two neighbours; the channel-major weight association
    below mirrors its separable accumulation.
    """
    in_h, in_w = image.shape[:2]
    if (in_h, in_w) == (height, width):
        return image

    def axis(in_length: int, out_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        src = (np.arange(out_length, dtype=np.float64) + 0.5) * (in_length / out_length) - 0.5
        src = np.clip(src, 0.0, in_length - 1)
        lo = np.floor(src).astype(np.int64)
        hi = np.minimum(lo + 1, in_length - 1)
        frac = (src - lo).astype(np.float32)
        return lo, hi, frac, (1.0 - (src - lo)).astype(np.float32)

    row_lo, row_hi, row_frac, row_inv = axis(in_h, height)
    col_lo, col_hi, col_frac, col_inv = axis(in_w, width)
    top = image[row_lo][:, col_lo] * col_inv[None, :, None] + image[row_lo][:, col_hi] * col_frac[None, :, None]
    bottom = image[row_hi][:, col_lo] * col_inv[None, :, None] + image[row_hi][:, col_hi] * col_frac[None, :, None]
    return (top * row_inv[:, None, None] + bottom * row_frac[:, None, None]).astype(np.float32)


def preprocess_image(image) -> ImageRequest:
    """PIL RGB image -> normalized patch rows in the Qwen3-VL layout.

    Rows are ordered ``(hb, wb, hi, wi)`` with per-row channels ``(C, temporal, ph, pw)`` —
    the layout the tower's flattened Conv3d weight expects (HF ``patchify`` /
    comfy ``qwen2vl_patchify``).
    """
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = pixels.shape[:2]
    h_bar, w_bar = smart_resize(height, width)
    if (h_bar, w_bar) != (height, width):
        pixels = _bilinear_resize(pixels, h_bar, w_bar)
    mean = np.array(IMAGE_MEAN, dtype=np.float32)
    std = np.array(IMAGE_STD, dtype=np.float32)
    pixels = (pixels - mean) / std

    gh, gw = h_bar // PATCH_SIZE, w_bar // PATCH_SIZE
    channels = pixels.transpose(2, 0, 1)  # (C, H, W)
    patches = channels.reshape(
        3, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE
    )
    patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)  # (hb, wb, hi, wi, C, ph, pw)
    patches = np.stack([patches, patches], axis=5)  # temporal patch: the frame repeated
    return ImageRequest(patches.reshape(gh * gw, -1), (1, gh, gw))


def build_request_tokens(
    tokenizer_json: str | Path,
    prompt: str,
    requests: Sequence[ImageRequest],
    audio_count: int = 0,
) -> tuple[list[int], np.ndarray]:
    """H3's FL2VA/Ref2VA presentation: per image a ``"<Picture i>: "`` label and a vision block
    (``<|vision_start|>`` + one ``<|image_pad|>`` per merged patch + ``<|vision_end|>``), then
    per reference audio a bare ``"<Audio j>: "`` label (audio never enters the conditioner),
    then the prompt verbatim. No chat template, no special tokens on the text.

    Returns the token ids and the per-row modality tags (the whole vision block including the
    flanking tokens is tagged *video* — that tag is what the DiT's AdaLN keys off).
    """
    from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO

    token_ids: list[int] = []
    tags: list[int] = []
    for index, request in enumerate(requests):
        label = tokenize_prompt(tokenizer_json, f"<Picture {index + 1}>: ")
        block = (
            [VISION_START_TOKEN]
            + [IMAGE_PAD_TOKEN] * request.merged_tokens
            + [VISION_END_TOKEN]
        )
        token_ids += label + block
        tags += [TAG_TEXT] * len(label) + [TAG_VIDEO] * len(block)
    for index in range(audio_count):
        label = tokenize_prompt(tokenizer_json, f"<Audio {index + 1}>: ")
        token_ids += label
        tags += [TAG_TEXT] * len(label)
    prompt_ids = tokenize_prompt(tokenizer_json, prompt)
    token_ids += prompt_ids
    tags += [TAG_TEXT] * len(prompt_ids)
    return token_ids, np.array(tags, dtype=np.int64)


def build_mrope_positions(
    token_ids: Sequence[int],
    requests: Sequence[ImageRequest],
) -> np.ndarray:
    """``(seq, 3)`` (t, h, w) M-RoPE positions — the single-batch, images-only port of
    upstream ``get_rope_index`` (mlx-vlm ``qwen3_vl.language`` == comfy
    ``qwen2vl_mrope_position_ids``).

    Text runs sequentially on all three axes. A vision block's tokens take ``t`` constant at the
    block's start, ``h``/``w`` the row-major merged-grid coordinates, all offset by the running
    text position. Whatever follows the block resumes at ``start + max(merged_h, merged_w)`` —
    as if the image spanned the largest merged dimension on every axis.
    """
    merge = MERGE_SIZE
    ids = list(token_ids)
    positions = np.zeros((len(ids), 3), dtype=np.int64)
    cursor = 0  # next unassigned token
    st_idx = 0  # position value the current segment starts from
    for request in requests:
        t, h, w = request.grid_thw
        if t != 1:
            raise ValueError(f"FL2VA keyframe grids must be single-frame (t=1), got t={t}")
        mh, mw = h // merge, w // merge
        n_tokens = t * mh * mw
        first_pad = ids.index(IMAGE_PAD_TOKEN, cursor)
        # label + vision_start (anything since the previous block) advance all axes by one per token
        text_len = first_pad - cursor
        if text_len:
            positions[cursor:first_pad, :] = st_idx + np.arange(text_len)[:, None]
        start = st_idx + text_len
        positions[first_pad : first_pad + n_tokens, 0] = start
        h_axis, w_axis = np.meshgrid(np.arange(mh), np.arange(mw), indexing="ij")
        positions[first_pad : first_pad + n_tokens, 1] = start + h_axis.reshape(-1)
        positions[first_pad : first_pad + n_tokens, 2] = start + w_axis.reshape(-1)
        cursor = first_pad + n_tokens  # the vision_end token
        st_idx = start + max(mh, mw)
    if cursor < len(ids):
        tail = len(ids) - cursor
        positions[cursor:, :] = st_idx + np.arange(tail)[:, None]
    return positions


def build_mrope_tables(positions: np.ndarray, cfg: TextConfig, *, dtype=None):
    """Interleaved M-RoPE cos/sin tables shaped for :func:`apply_rope_half`.

    Upstream (``Qwen3VLTextRopeRotaryEmbedding``): 64 inverse frequencies over the head dim,
    one angle set per axis; H replaces every 3rd frequency from dim 1, W from dim 2 (sections
    ``[24, 20, 20]``); the composed 64 angles are duplicated split-half. With all three
    position axes equal this degenerates to plain 1-D RoPE.
    """
    import mlx.core as mx

    dtype = mx.bfloat16 if dtype is None else dtype
    half = cfg.head_dim // 2
    dims = np.arange(half, dtype=np.float32)
    inv = np.power(np.float32(cfg.theta), -(2.0 * dims / cfg.head_dim))
    freqs = positions.astype(np.float32)[:, :, None] * inv[None, None, :]  # (seq, 3, half)
    composed = freqs[:, 0].copy()
    composed[:, 1 : MROPE_SECTION[1] * 3 : 3] = freqs[:, 1, 1 : MROPE_SECTION[1] * 3 : 3]
    composed[:, 2 : MROPE_SECTION[2] * 3 : 3] = freqs[:, 2, 2 : MROPE_SECTION[2] * 3 : 3]
    cos = np.cos(composed).astype(np.float32)
    sin = np.sin(composed).astype(np.float32)
    return mx.array(cos)[None, None].astype(dtype), mx.array(sin)[None, None].astype(dtype)


def encode_vision_request(
    text_store: MLXTensorStore,
    vision_tower_path: str | Path,
    tokenizer_json: str | Path,
    prompt: str,
    images: list,
    audio_count: int = 0,
    *,
    cfg: TextConfig | None = None,
    bits: int = 4,
    group_size: int = 64,
    tower_dtype=None,
    progress: Callable[[str, int, int, int], None] | None = None,
    memory_limit_bytes: int | None = None,
):
    """Encode an FL2VA request into the conditioner's layer-50 hidden state.

    Returns ``(hidden (1, seq, 5120) bf16, token_tags (seq,) int64)``.
    """
    import mlx.core as mx
    from minimax_h3_mlx.vision import load_vision_tower

    cfg = cfg or TextConfig()
    if tower_dtype is None:
        tower_dtype = mx.float32  # the serving environment computes the tower in float32

    requests = [preprocess_image(image) for image in images]
    token_ids, tags = build_request_tokens(tokenizer_json, prompt, requests, audio_count)
    positions = build_mrope_positions(token_ids, requests)
    rope = build_mrope_tables(positions, cfg)
    embeds = embed_token_ids(text_store, token_ids)
    image_rows = mx.array(
        np.flatnonzero(np.array(token_ids) == IMAGE_PAD_TOKEN), dtype=mx.int32
    )

    spliced = embeds
    deepstack_embeds = None
    if requests:
        patches = mx.array(np.concatenate([request.patches for request in requests])).astype(tower_dtype)
        grids = np.array([request.grid_thw for request in requests], dtype=np.int64)
        tower = load_vision_tower(str(vision_tower_path), dtype=tower_dtype)
        try:
            merged, deepstack = tower(patches, grids)
            mx.eval(merged, *deepstack)
            merged = mx.stop_gradient(merged)
            deepstack = [mx.stop_gradient(feature) for feature in deepstack]
            mx.eval(merged, *deepstack)
        finally:
            del tower
            gc.collect()
            clear_mlx_cache()

        # Exact splice: scatter the vision embeddings into zeros (0 + v carries no rounding),
        # then select rows with `where` — mlx has no set-style scatter.
        updates = mx.zeros_like(embeds).at[0, image_rows].add(merged.astype(embeds.dtype))
        row_mask = mx.array(np.array(token_ids) == IMAGE_PAD_TOKEN)[None, :, None]
        spliced = mx.where(row_mask, updates, embeds)
        deepstack_embeds = [feature.astype(embeds.dtype) for feature in deepstack]
    mx.eval(spliced)

    hidden = encode_token_ids(
        text_store,
        token_ids,
        cfg=cfg,
        bits=bits,
        group_size=group_size,
        progress=progress,
        memory_limit_bytes=memory_limit_bytes,
        inputs_embeds=spliced,
        rope_tables=rope,
        deepstack_embeds=deepstack_embeds,
        image_rows=image_rows,
    )
    return hidden, tags


__all__ = [
    "IMAGE_MEAN",
    "IMAGE_STD",
    "MROPE_SECTION",
    "ImageRequest",
    "build_mrope_positions",
    "build_mrope_tables",
    "build_request_tokens",
    "encode_vision_request",
    "preprocess_image",
    "smart_resize",
]
