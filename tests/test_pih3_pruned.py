"""Tests for the pi-H3 pruned-checkpoint path: schedule, table conditioning, DWD head."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from h3stream.config import H3Request
from h3stream.runner import _build_schedulers
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import AdaLayerNormModulation, TimeTable
from minimax_h3_mlx.dwd_head import COLOR_MEAN, COLOR_STD, DWDHead, build_geometry


# -- pi-Flow schedule ----------------------------------------------------------------------


def test_piflow_two_step_sigmas_match_comfyui():
    """ComfyUI's get_piflow_schedule at steps=2, max_raw_t=0.93, fss=0.6, shifts 12/3."""

    request = H3Request(prompt="x", steps=2, schedule="piflow", max_raw_t=0.93,
                        min_raw_t=0.0, final_step_size_scale=0.6)
    video, audio = _build_schedulers(2, request)

    def shift(u, s):
        return s * u / (1.0 + (s - 1.0) * u)

    # raw_t = linspace(0.93, 0.93*0.6/(1+0.6), 2) = [0.93, 0.34875]
    raw_t = [0.93, 0.93 * 0.6 / 1.6]
    expected_video = [shift(raw_t[0], 12.0), shift(raw_t[1], 12.0), 0.0]
    expected_audio = [shift(raw_t[0], 3.0), shift(raw_t[1], 3.0), 0.0]
    assert np.allclose(video.sigmas.tolist(), expected_video, atol=1e-6)
    assert np.allclose(audio.sigmas.tolist(), expected_audio, atol=1e-6)
    assert len(video.timesteps.tolist()) == 2
    # timesteps are t = 1 - sigma of the rows the model is conditioned on
    assert np.allclose(video.timesteps.tolist(), [1.0 - s for s in expected_video[:-1]], atol=1e-6)


def test_piflow_sigmas_strictly_decreasing():
    for steps in (2, 4, 8):
        request = H3Request(prompt="x", steps=steps, schedule="piflow")
        video, audio = _build_schedulers(steps, request)
        for sigmas in (video.sigmas.tolist(), audio.sigmas.tolist()):
            assert sigmas[-1] == 0.0
            assert all(b < a for a, b in zip(sigmas, sigmas[1:]))
        assert len(video.timesteps.tolist()) == steps


def test_dwd_requires_piflow():
    with pytest.raises(ValueError):
        H3Request(prompt="x", steps=2, dwd_decode=True)


def test_uniform_schedule_unchanged():
    request = H3Request(prompt="x", steps=4)
    video, _audio = _build_schedulers(4, request)
    # the released linspace(1, 0, 5) grid shifted by 12
    assert video.sigmas.tolist()[0] == 1.0
    assert video.sigmas.tolist()[-1] == 0.0
    assert len(video.sigmas.tolist()) == 5


# -- pruned timestep table ------------------------------------------------------------------


def pruned_config(**overrides) -> DiTConfig:
    base = dict(
        hidden_size=64,
        num_layers=1,
        token_refiner_num_layers=1,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        latents_dim=4,
        audio_latents_dim=4,
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=64,
        time_embed_dim=32,
        adaln_out_features=3 * 6 * 64,
        final_adaln_out_features=2 * 64,
        rope_inv_freq_len=2,
        pruned_adaln=True,
        time_table_size=9,
        adaln_rank=8,
    )
    base.update(overrides)
    return DiTConfig(**base)


def test_time_table_interpolation_and_clamping():
    config = pruned_config()
    table = TimeTable(config)
    ramp = np.arange(config.time_table_size, dtype=np.float32)[:, None] * np.ones((1, 8), np.float32)
    table.adaln_t_table = mx.array(ramp)

    # t in [0, 1] maps to pos = t * 8; halfway between rows interpolates linearly.
    out = table(mx.array([0.0, 0.25, 0.5, 1.0], dtype=mx.float32))
    assert np.allclose(np.array(out)[:, 0], [0.0, 2.0, 4.0, 8.0], atol=1e-6)

    # out-of-range t clamps to the curve ends instead of reading past the table
    out = table(mx.array(np.array([-0.5, 1.5], dtype=np.float32)))
    assert np.allclose(np.array(out)[:, 0], [0.0, 8.0], atol=1e-6)


def test_pruned_adaln_projection_has_no_silu():
    config = pruned_config()
    module = AdaLayerNormModulation(config)
    assert module.linear.weight.shape == (config.adaln_out_features, 8)

    weight = np.arange(config.adaln_out_features * 8, dtype=np.float32).reshape(-1, 8) / 8.0
    bias = np.ones(config.adaln_out_features, dtype=np.float32) * 0.25
    module.linear.weight = mx.array(weight)
    module.linear.bias = mx.array(bias)

    temb = mx.array([[1.0] * 8], dtype=mx.float32)
    chunks = module(temb)

    # linear(temb) with no activation, sliced exactly as the chunks are
    raw = (weight @ np.ones((8, 1), dtype=np.float32) + bias[:, None]).astype(np.float32)
    raw = raw.reshape(3, 6 * config.hidden_size)  # 3 modality rows for the one timestep
    assert len(chunks) == 6
    for index, chunk in enumerate(chunks):
        expected = raw[:, index * config.hidden_size : (index + 1) * config.hidden_size]
        assert np.allclose(np.array(chunk), expected, atol=1e-4)


def test_pruned_modulation_row_layout_unchanged():
    """Six chunks x three modality rows per timestep, addressed like the unpruned table."""

    config = pruned_config()
    module = AdaLayerNormModulation(config)
    temb = mx.zeros((2, 8), dtype=mx.float32)  # two distinct timesteps
    chunks = module(temb)
    assert len(chunks) == 6
    for chunk in chunks:
        assert chunk.shape == (2 * 3, config.hidden_size)


# -- DWD head -------------------------------------------------------------------------------


@pytest.mark.parametrize("T,H,W", [(2, 4, 6), (7, 5, 5), (12, 24, 40), (37, 24, 40)])
def test_geometry_tiles_every_token_once(T, H, W):
    geo = build_geometry(T, H, W)

    token_rows = set()
    for b in range(geo.num_blocks):
        n_b = min(T, (b + 1) * 5) - b * 5
        token_rows.update(range(geo.token_offsets[b], geo.token_offsets[b] + n_b * H * W))
    token_rows_sorted = np.array(sorted(token_rows))
    total_rows = sum(geo.seg_rows)

    for parity in (0, 1):
        queries = np.concatenate([np.array(t).reshape(-1) for t in geo.window_q[parity]])
        token_queries = np.array(sorted(row for row in queries.tolist() if row in token_rows))
        # every token row is a window query exactly once per parity
        assert np.array_equal(token_queries, token_rows_sorted)
        # keys add the globals of the covered blocks; all indices stay in range
        assert queries.min() >= 0
        for table in geo.window_k[parity]:
            assert np.array(table).max() < total_rows
        # rope ids of global rows stay zero (no rotation)
        ids = np.array(geo.rope_ids[parity])
        for b in range(geo.num_blocks):
            global_start = geo.token_offsets[b] + geo.seg_rows[b] - 5
            assert np.allclose(ids[global_start : global_start + 5], 0.0)
        # ids live in [-1, 1)
        assert ids[token_rows_sorted].min() >= -1.0 and ids[token_rows_sorted].max() < 1.0

    # frame count: 4T - 3*ceil(T/5)  (the video VAE's 17n+5 grid)
    frames = sum(4 * (min(T, (b + 1) * 5) - b * 5) - 3 for b in range(geo.num_blocks))
    assert frames == 4 * T - 3 * geo.num_blocks


def test_head_output_shape_and_range():
    T, H2, W2 = 7, 2, 3  # -> 32x48 pixels, 4*7-3*2 = 22 frames
    head = DWDHead(in_dim=32, dim=16, heads=2, head_dim=8, num_layers=2, ffn_mult=2, adaln_rank=8)
    features = (mx.random.normal((T * H2 * W2, 32)) * 0.05).astype(mx.bfloat16)
    temb = mx.zeros((8,), dtype=mx.float32)
    pixels = head(features, temb, T, H2, W2)
    assert pixels.shape == (22, 2 * H2 * 16, 2 * W2 * 16, 3)
    values = np.array(pixels)
    assert np.isfinite(values).all()
    assert values.min() >= 0.0 and values.max() <= 1.0


def test_head_matches_naive_global_attention():
    """With one native block and one window per parity, the windowed math *is* global
    attention over the block's rows -- so the batched implementation must equal a literal
    global-attention evaluation of the same weights."""

    T, H2, W2 = 3, 2, 2  # one temporal window per parity, one spatial window
    head = DWDHead(in_dim=32, dim=16, heads=2, head_dim=8, num_layers=2, ffn_mult=2, adaln_rank=8)
    rng = np.random.default_rng(0)

    def tiny(value):
        return mx.array((rng.normal(size=np.shape(value)) * 0.02).astype(np.float32))

    from mlx.utils import tree_flatten

    def walk(target, parts):
        for part in parts:
            target = target[int(part)] if isinstance(target, list) else getattr(target, part)
        return target

    for path, value in tree_flatten(head.parameters()):
        parts = path.split(".")
        target = walk(head, parts[:-1])
        setattr(target, parts[-1], tiny(value))

    features = (mx.random.normal((T * H2 * W2, 32)) * 0.1).astype(mx.bfloat16)
    temb = mx.ones((8,), dtype=mx.float32) * 0.1
    got = np.array(head(features, temb, T, H2, W2))

    ref = naive_global_reference(head, features, temb, T, H2, W2)
    assert got.shape == ref.shape
    assert np.abs(got.astype(np.float64) - ref.astype(np.float64)).max() < 5e-2


def naive_global_reference(head, features, temb, T, H2, W2):
    """Same weights, every row attending to every row of its block segment.

    Goes through the head's own dwd_norm_out, so this only isolates the attention
    pattern (batched windows vs literal global), not the modulation.
    """

    from minimax_h3_mlx.dwd_head import _rms_norm_f32
    from minimax_h3_mlx.video_vae import _apply_vit_rotary

    H, W = 2 * H2, 2 * W2
    geo = head.geometry(T, H, W)

    x = head.dwd_norm_out(features, temb)
    frames = x.reshape(T, H2 * W2, -1)
    registers = head.register_tokens.astype(x.dtype)[0]
    zero_row = mx.zeros((1, head.dim), dtype=x.dtype)
    segments = []
    for b in range(geo.num_blocks):
        n_b = min(T, (b + 1) * 5) - b * 5
        f = frames[b * 5 : b * 5 + n_b]
        expanded = head.feature_expand(f).reshape(n_b, H2, W2, 2, 2, head.dim)
        expanded = expanded.transpose(0, 1, 3, 2, 4, 5).reshape(n_b * H * W, head.dim)
        segments.append(mx.concatenate([expanded, mx.concatenate([registers, zero_row])], axis=0))

    scale = head.head_dim**-0.5
    for layer, block in enumerate(head.blocks):
        parity = layer % 2
        q_all, k_all, v_all = [], [], []
        for segment in segments:
            q, k, v = block.qkv(segment)
            q_all.append(q)
            k_all.append(k)
            v_all.append(v)
        q_all = mx.concatenate(q_all)
        k_all = mx.concatenate(k_all)
        v_all = mx.concatenate(v_all)
        q_all = _rms_norm_f32(q_all, None, block.attn.eps)
        k_all = _rms_norm_f32(k_all, None, block.attn.eps)
        cos, sin = head.rope(geo.rope_ids[parity][None])
        q_all = _apply_vit_rotary(q_all[None], cos, sin)[0]
        k_all = _apply_vit_rotary(k_all[None], cos, sin)[0]

        new_segments = []
        for b, segment in enumerate(segments):
            rows = segment.shape[0]
            start = geo.token_offsets[b]
            q = q_all[start : start + rows].transpose(1, 0, 2)[None]
            k = k_all[start : start + rows].transpose(1, 0, 2)[None]
            v = v_all[start : start + rows].transpose(1, 0, 2)[None]
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            out = out[0].transpose(1, 0, 2).reshape(rows, head.heads * head.head_dim)
            new_segments.append(block.post_attention(out, segment))
        segments = new_segments

    pieces = []
    for b, segment in enumerate(segments):
        n_b = min(T, (b + 1) * 5) - b * 5
        y = head.norm_out(segment[: n_b * H * W]).reshape(n_b, H, W, head.dim)
        first = head.first_frame_proj_out(y[:1]).reshape(H, W, 3, 1, 16, 16)
        first = first.transpose(3, 2, 0, 4, 1, 5).reshape(1, 3, H * 16, W * 16)
        rest = head.proj_out(y[1:]).reshape(n_b - 1, H, W, 3, 4, 16, 16)
        rest = rest.transpose(0, 4, 3, 1, 5, 2, 6).reshape((n_b - 1) * 4, 3, H * 16, W * 16)
        pieces.append(mx.concatenate([first, rest]))
    pixels = mx.concatenate(pieces).astype(mx.float32)
    mean = mx.array(COLOR_MEAN).reshape(1, -1, 1, 1)
    std = mx.array(COLOR_STD).reshape(1, -1, 1, 1)
    pixels = mx.clip(pixels * std + mean, -1.0, 1.0)
    return np.array(((pixels + 1.0) * 0.5).transpose(0, 2, 3, 1))
