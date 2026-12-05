"""Unit tests for the FL2VA streaming pieces: presentation, M-RoPE, preprocessing, integration."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx.nn")
pytest.importorskip("PIL")

from mlx.utils import tree_flatten

from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache
from h3stream.mlx_text_stream import (
    TextConfig,
    build_rope,
    encode_token_ids,
    make_text_layer,
    text_layer_lease,
)
from h3stream.mlx_vision_stream import (
    IMAGE_PAD_TOKEN,
    MROPE_SECTION,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
    ImageRequest,
    build_mrope_positions,
    build_mrope_tables,
    build_request_tokens,
    preprocess_image,
    smart_resize,
)


@pytest.fixture
def stub_tokens(monkeypatch):
    """Deterministic token ids for label and prompt text."""
    import h3stream.mlx_vision_stream as module

    real = module.tokenize_prompt
    monkeypatch.setattr(
        module, "tokenize_prompt", lambda path, text: [1000 + (ord(ch) % 900) for ch in text]
    )
    yield
    monkeypatch.setattr(module, "tokenize_prompt", real)


def test_smart_resize_matches_processor_semantics():
    # exact multiples pass through untouched
    assert smart_resize(384, 640) == (384, 640)
    # rounding to the 32-pixel factor
    assert smart_resize(100, 60) == (96, 64)
    # the min-pixel floor lifts tiny images
    assert smart_resize(16, 16) == (64, 64)
    # the max-pixel cap keeps 32-multiples inside the budget
    h, w = smart_resize(7200, 7200)
    assert h * w <= 12845056 and h % 32 == 0 and w % 32 == 0


def test_preprocess_image_layout_and_normalization():
    from PIL import Image

    image = Image.new("RGB", (64, 64), color=(255, 128, 0))
    request = preprocess_image(image)
    assert request.grid_thw == (1, 4, 4)
    assert request.patches.shape == (16, 3 * 2 * 16 * 16)
    assert request.merged_tokens == 4
    # Qwen3-VL normalization: white -> +1, black -> -1 (mean/std 0.5 over [0, 1])
    assert np.allclose(request.patches[:, : 2 * 16 * 16], 1.0)
    assert np.allclose(request.patches[:, 4 * 16 * 16 :], -1.0)
    assert np.allclose(request.patches[:, 2 * 16 * 16 : 4 * 16 * 16], (128 / 255 - 0.5) / 0.5, atol=1e-5)


def test_preprocess_image_resizes_off_grid_inputs():
    from PIL import Image

    image = Image.new("RGB", (100, 60), color=(64, 64, 64))
    request = preprocess_image(image)
    assert request.grid_thw == (1, 4, 6)  # 64x96 after smart_resize (h, w)
    assert request.patches.shape == (24, 1536)
    assert np.allclose(request.patches, (64 / 255 - 0.5) / 0.5, atol=1e-5)


def test_build_request_tokens_structure(stub_tokens):
    request = ImageRequest(np.zeros((16, 1536), dtype=np.float32), (1, 4, 4))
    token_ids, tags = build_request_tokens(Path("x"), "hello", [request])
    start = token_ids.index(VISION_START_TOKEN)
    end = token_ids.index(VISION_END_TOKEN)
    # the "<Picture 1>: " label (13 stubbed characters), then start + 4 pads + end, then "hello"
    assert start == len("<Picture 1>: ")
    assert end - start - 1 == request.merged_tokens
    assert token_ids[start + 1 : end] == [IMAGE_PAD_TOKEN] * request.merged_tokens
    assert len(token_ids) == end + 1 + 5
    # tags: label text (1), the whole vision block video (0), prompt text (1)
    assert list(tags[:start]) == [1] * start
    assert list(tags[start : end + 1]) == [0] * (end + 1 - start)
    assert list(tags[end + 1 :]) == [1] * (len(token_ids) - end - 1)


def test_build_mrope_positions_single_image():
    label = [11, 12]  # two label tokens
    pads = 6  # merged grid 2x3
    token_ids = label + [VISION_START_TOKEN] + [IMAGE_PAD_TOKEN] * pads + [VISION_END_TOKEN] + [21, 22]
    request = ImageRequest(np.zeros((12, 1536), dtype=np.float32), (1, 4, 6))
    positions = build_mrope_positions(token_ids, [request])
    assert positions.shape == (len(token_ids), 3)
    # label tokens count up on every axis
    assert np.array_equal(positions[:2], [[0, 0, 0], [1, 1, 1]])
    # vision_start takes text position 2; pads start at 3 (start = 2 + 1)
    assert np.array_equal(positions[2], [2, 2, 2])
    pads_pos = positions[3:9]
    assert np.array_equal(pads_pos[:, 0], [3] * 6)
    assert np.array_equal(pads_pos[:, 1], [3, 3, 3, 4, 4, 4])
    assert np.array_equal(pads_pos[:, 2], [3, 4, 5, 3, 4, 5])
    # trailing text (vision_end + prompt) resumes at start + max(merged_h, merged_w) = 3 + 3
    assert np.array_equal(positions[9:], [[6, 6, 6], [7, 7, 7], [8, 8, 8]])


def test_build_mrope_positions_two_images():
    token_ids = (
        [5]
        + [VISION_START_TOKEN] + [IMAGE_PAD_TOKEN] + [VISION_END_TOKEN]  # 1x2x2 grid
        + [6]
        + [VISION_START_TOKEN] + [IMAGE_PAD_TOKEN] * 4 + [VISION_END_TOKEN]  # 1x4x4 grid
        + [7]
    )
    requests = [
        ImageRequest(np.zeros((4, 1536), dtype=np.float32), (1, 2, 2)),
        ImageRequest(np.zeros((16, 1536), dtype=np.float32), (1, 4, 4)),
    ]
    positions = build_mrope_positions(token_ids, requests)
    # first block: label + vision_start are text [0, 1]; the pad sits at 2;
    # vision_end resumes at 2 + max(merged 1, 1) = 3
    assert np.array_equal(positions[0], [0, 0, 0])
    assert np.array_equal(positions[2], [2, 2, 2])
    assert np.array_equal(positions[3], [3, 3, 3])
    # second block: end/label/start are text [3, 4, 5]; pads at 6 on a 2x2 merged grid;
    # the final vision_end + prompt resume at 6 + 2 = 8
    assert np.array_equal(positions[4], [4, 4, 4])
    assert np.array_equal(positions[6:10][:, 0], [6] * 4)
    assert np.array_equal(positions[6:10][:, 1], [6, 6, 7, 7])
    assert np.array_equal(positions[6:10][:, 2], [6, 7, 6, 7])
    assert np.array_equal(positions[10], [8, 8, 8])
    assert np.array_equal(positions[11], [9, 9, 9])


def test_mrope_tables_degenerate_text_equals_plain_rope():
    cfg = TextConfig(head_dim=16, theta=10000.0)
    seq = 7
    positions = np.tile(np.arange(seq, dtype=np.int64)[:, None], (1, 3))
    cos_a, sin_a = build_mrope_tables(positions, cfg)
    cos_b, sin_b = build_rope(seq, cfg)
    assert mx.array_equal(cos_a, cos_b)
    assert mx.array_equal(sin_a, sin_b)


def test_mrope_tables_interleave_rule():
    cfg = TextConfig(head_dim=128, theta=5_000_000.0)
    half = cfg.head_dim // 2
    assert half >= MROPE_SECTION[1] * 3  # the [24, 20, 20] split fits the real head dim
    positions = np.array([[3, 5, 7]], dtype=np.int64)
    cos, sin = build_mrope_tables(positions, cfg)
    dims = np.arange(half, dtype=np.float32)
    inv = np.power(np.float32(cfg.theta), -(2.0 * dims / cfg.head_dim))
    t_ang, h_ang, w_ang = 3 * inv, 5 * inv, 7 * inv
    expected = t_ang.copy()
    h_len = MROPE_SECTION[1] * 3
    w_len = MROPE_SECTION[2] * 3
    expected[1:h_len:3] = h_ang[1:h_len:3]
    expected[2:w_len:3] = w_ang[2:w_len:3]
    got_cos = np.array(cos.astype(mx.float32))[0, 0, 0]
    np.testing.assert_allclose(got_cos, np.cos(expected), atol=2e-3)
    got_sin = np.array(sin.astype(mx.float32))[0, 0, 0]
    np.testing.assert_allclose(got_sin, np.sin(expected), atol=2e-3)


@contextmanager
def _lease(store, layer, cfg):
    with text_layer_lease(store, layer, cfg, bits=4, group_size=32) as module:
        yield module


def test_encode_token_ids_vision_path_matches_inline_reference(tmp_path: Path):
    """Splice + M-RoPE + deepstack through the streaming loop == the same ops run inline."""
    cfg = TextConfig(hidden=64, heads=4, kv_heads=2, head_dim=16, intermediate=128, layers=3,
                     theta=10000.0, vocab_size=128)
    import mlx.nn as nn

    mx.random.seed(5)
    embed = mx.random.normal((cfg.vocab_size, cfg.hidden)).astype(mx.bfloat16)
    layers = [make_text_layer(cfg, bits=4, group_size=32) for _ in range(cfg.layers)]
    mx.eval(embed, *[p for layer in layers for p in layer.parameters()])
    ids = [3, 7, 11, 5, 9]
    seq = len(ids)
    image_rows = mx.array([1, 2], dtype=mx.int32)
    n_image = 2

    weights = {"model.embed_tokens.weight": embed}
    for index, layer in enumerate(layers):
        weights.update(
            {f"model.layers.{index}.{name}": value for name, value in tree_flatten(layer.parameters())}
        )
    path = tmp_path / "text.safetensors"
    mx.save_safetensors(str(path), weights)
    del layers, weights, embed
    clear_mlx_cache()

    positions = np.zeros((seq, 3), dtype=np.int64)
    positions[:, 0] = np.arange(seq)
    positions[:, 1] = np.arange(seq) * 2
    positions[:, 2] = np.arange(seq) * 3
    rope = build_mrope_tables(positions, cfg)
    store = MLXTensorStore(path)
    table = store.load_group(["model.embed_tokens.weight"], evaluate=True)["model.embed_tokens.weight"]
    embeds = table[mx.array(ids)][None].astype(mx.bfloat16)
    vision_embeds = mx.random.normal((n_image, cfg.hidden)).astype(mx.bfloat16)
    deepstack = [mx.random.normal((n_image, cfg.hidden)).astype(mx.bfloat16) for _ in range(3)]
    # exact splice: scatter into zeros (0 + v is exact), then where-select
    updates = mx.zeros_like(embeds).at[0, image_rows].add(vision_embeds)
    row_mask = mx.array([False, True, True, False, False])[None, :, None]
    spliced = mx.where(row_mask, updates, embeds)
    mx.eval(spliced, vision_embeds, *deepstack)

    mask = nn.MultiHeadAttention.create_additive_causal_mask(seq, dtype=mx.bfloat16)
    hidden = spliced
    for index in range(cfg.layers):
        with _lease(store, index, cfg) as module:
            hidden = module(hidden, mask, rope)
            hidden = hidden.at[0, image_rows].add(deepstack[index])
            mx.eval(hidden)
    expected = hidden

    actual = encode_token_ids(
        store,
        ids,
        cfg=cfg,
        bits=4,
        group_size=32,
        inputs_embeds=spliced,
        rope_tables=rope,
        deepstack_embeds=deepstack,
        image_rows=image_rows,
    )
    assert float(mx.max(mx.abs(actual - expected)).item()) == 0.0


def test_build_packed_sequence_first_last_anchors():
    import mlx.core as mx

    from minimax_h3_mlx.packing import _temporal_position_grid, _temporal_position_span, build_packed_sequence

    text_tags = np.ones((11,), dtype=np.int64)
    latent_h, latent_w, num_latent_frames, num_audio = 6, 10, 37, 200
    layout = build_packed_sequence(
        text_tags, num_latent_frames, latent_h, latent_w, num_audio, (1, 2, 2), ("first", "last")
    )
    rows_per_frame = (latent_h // 2) * (latent_w // 2)  # 30
    assert layout.num_condition_video_rows == 2 * rows_per_frame
    positions = np.array(layout.position_ids.astype(mx.float32))
    first_lo = 11  # condition_start
    last_lo = 11 + rows_per_frame
    # the first anchor sits at the sequence's start-of-media rotary time
    assert np.allclose(positions[first_lo : first_lo + rows_per_frame, 0], 11.0)
    # the last anchor follows the reference's keyframe formula: total spanned time minus one
    # nominal frame (5/3) -- see minimax_h3_mlx.packing's keyframe-anchor comment
    expected_last = 11.0 + _temporal_position_span(num_latent_frames) - 5.0 / 3.0
    assert np.allclose(positions[last_lo : last_lo + rows_per_frame, 0], expected_last, atol=1e-4)
    assert expected_last > float(_temporal_position_grid(num_latent_frames, 11.0)[-1])
    # condition rows carry the spatial grid; target rows follow after audio
    assert layout.video_indices.shape[0] == 2 * rows_per_frame + num_latent_frames * rows_per_frame


def test_build_request_tokens_with_audio_labels(stub_tokens):
    request = ImageRequest(np.zeros((4, 1536), dtype=np.float32), (1, 2, 2))
    token_ids, tags = build_request_tokens(Path("x"), "hello", [request], audio_count=2)
    start = token_ids.index(VISION_START_TOKEN)
    end = token_ids.index(VISION_END_TOKEN)
    # audio labels come after the vision block, before the prompt: "<Audio 1>: " then "<Audio 2>: "
    audio_label = [1000 + (ord(c) % 900) for c in "<Audio 1>: "]
    assert token_ids[end + 1 : end + 1 + len(audio_label)] == audio_label
    assert tags[start : end + 1].sum() == 0  # vision block video-tagged
    assert (tags[end + 1 :] == 1).all()  # audio labels and prompt are text


def test_build_packed_sequence_reference_audio():
    from minimax_h3_mlx.packing import AUDIO_CHANNELS, build_packed_sequence, build_row_timesteps

    text_tags = np.ones((11,), dtype=np.int64)
    layout = build_packed_sequence(
        text_tags, 37, 24, 40, 200, (1, 2, 2), (), ref_audio_latents=50
    )
    assert layout.num_condition_audio_rows == 50 * AUDIO_CHANNELS
    assert layout.sequence_length == 11 + 50 * 2 + 200 * 2 + 37 * 20 * 12

    distinct, inverse = build_row_timesteps(layout, 0.5, 0.3, 0.999, 1.0)
    rows_t = np.array(distinct)[np.array(inverse)]
    a_idx = np.array(layout.audio_indices.tolist())
    assert (rows_t[a_idx[: 50 * 2]] == 1.0).all()  # reference rows pinned clean
    assert (rows_t[a_idx[50 * 2 :]] == 0.3).all()  # target rows follow the audio schedule

    pos = np.array(layout.position_ids)
    # per-block channel-major: [ch0 ref, ch1 ref, ch0 target, ch1 target]
    times = [float(pos[a_idx[i], 0]) for i in (0, 49, 50, 99, 100, 299, 300, 499)]
    assert times == [11.0, 60.0, 11.0, 60.0, 61.0, 260.0, 61.0, 260.0]
    # the whole target timeline (audio and video) shifts past the reference span
    v_idx = np.array(layout.video_indices.tolist())
    assert float(pos[v_idx[0], 0]) == 61.0

    # zero references reproduces the plain grid byte for byte
    plain = build_packed_sequence(text_tags, 37, 24, 40, 200, (1, 2, 2), ())
    again = build_packed_sequence(text_tags, 37, 24, 40, 200, (1, 2, 2), (), 0)
    assert np.array_equal(np.array(plain.position_ids), np.array(again.position_ids))
    assert plain.sequence_length == again.sequence_length


def test_build_packed_sequence_reference_image_rows():
    from minimax_h3_mlx.packing import build_packed_sequence, build_row_timesteps

    text_tags = np.ones((11,), dtype=np.int64)
    layout = build_packed_sequence(
        text_tags, 37, 24, 40, 200, (1, 2, 2), (), ref_audio_latents=50,
        ref_image_grids=((12, 30),),
    )
    ref_rows = (12 // 2) * (30 // 2)
    assert layout.num_condition_video_rows == ref_rows  # ref rows count as video conditions
    assert layout.sequence_length == 11 + ref_rows + 100 + 400 + 37 * 240

    distinct, inverse = build_row_timesteps(layout, 0.5, 0.3, 0.999, 1.0)
    rows_t = np.array(distinct)[np.array(inverse)]
    v_idx = np.array(layout.video_indices.tolist())
    a_idx = np.array(layout.audio_indices.tolist())
    assert (rows_t[v_idx[:ref_rows]] == 0.999).all()  # ref image rows pinned at the aug level
    pos = np.array(layout.position_ids)
    assert (pos[v_idx[:ref_rows], 0] == 11.0).all()  # image sits at the cursor
    assert pos[a_idx[0], 0] == 12.0  # audio starts after the image's span
    assert pos[a_idx[100], 0] == 62.0  # target audio after the audio reference
    assert pos[v_idx[ref_rows], 0] == 62.0  # target video at the shifted origin

    plain = build_packed_sequence(text_tags, 37, 24, 40, 200, (1, 2, 2), ())
    again = build_packed_sequence(text_tags, 37, 24, 40, 200, (1, 2, 2), (), 0, ())
    assert np.array_equal(np.array(plain.position_ids), np.array(again.position_ids))
