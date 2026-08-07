from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten

from h3stream.mlx_dit_shell import streamed_dit_lease
from h3stream.mlx_blocks import _make_chunked_attention
from h3stream.mlx_store import clear_mlx_cache
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import Attention, MiniMaxH3DiT


def config() -> DiTConfig:
    return DiTConfig(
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
    )


def quantize_like_ddalcu(model, *, bits=4, group_size=32):
    suffixes = (
        "attn.qkv_proj",
        "attn.out_proj",
        "mlp.fc1",
        "mlp.fc2",
        "adaln_proj.linear",
        "condition_proj",
    )

    def predicate(path, module):
        if isinstance(module, nn.Linear) and path.endswith(suffixes):
            return {"bits": bits, "group_size": group_size, "mode": "affine"}
        return False

    nn.quantize(model, bits=bits, group_size=group_size, mode="affine", class_predicate=predicate)


@pytest.mark.parametrize("chunked", [False, True])
def test_attention_uses_contiguous_q_k_v_checkpoint_layout(chunked):
    """Catch the silent QKV interleave bug that produced texture-only video."""

    cfg = DiTConfig(
        hidden_size=4,
        num_attention_heads=2,
        attention_head_dim=2,
        ffn_hidden_size=8,
        time_embed_hidden_size=4,
        time_embed_dim=4,
        rope_inv_freq_len=1,
    )
    attn = _make_chunked_attention(cfg, 1) if chunked else Attention(cfg)
    # With one sequence row, SDPA returns V exactly.  Put 3*I only in the
    # checkpoint's final contiguous V block; Q and K are deliberately zero.
    attn.qkv_proj.weight = mx.concatenate(
        (mx.zeros((8, 4), dtype=mx.float32), 3 * mx.eye(4, dtype=mx.float32)), axis=0
    )
    attn.out_proj.weight = mx.eye(4, dtype=mx.float32)
    attn.q_norm.weight = mx.ones((2,), dtype=mx.float32)
    attn.k_norm.weight = mx.ones((2,), dtype=mx.float32)
    x = mx.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=mx.float32)
    got = attn(x)
    mx.eval(got)
    assert float(mx.max(mx.abs(got - 3 * x)).item()) < 1e-6


def test_complete_streamed_dit_matches_resident_reference(tmp_path: Path):
    cfg = config()
    mx.random.seed(13)
    reference = MiniMaxH3DiT(cfg)
    quantize_like_ddalcu(reference)
    mx.eval(reference.parameters())
    path = tmp_path / "transformer.safetensors"
    mx.save_safetensors(str(path), dict(tree_flatten(reference.parameters())))

    text_rows, audio_rows, video_rows = 3, 4, 6
    sequence = text_rows + audio_rows + video_rows
    text = mx.random.normal((1, text_rows, cfg.text_dim)).astype(mx.bfloat16)
    audio = mx.random.normal((1, audio_rows, cfg.audio_latents_dim)).astype(mx.float32)
    video = mx.random.normal((1, video_rows, cfg.video_patch_dim)).astype(mx.float32)
    text_idx = mx.arange(text_rows, dtype=mx.int32)
    audio_idx = mx.arange(text_rows, text_rows + audio_rows, dtype=mx.int32)
    video_idx = mx.arange(text_rows + audio_rows, sequence, dtype=mx.int32)
    tags = mx.concatenate((
        mx.full((text_rows,), 1, dtype=mx.int32),
        mx.full((audio_rows,), 2, dtype=mx.int32),
        mx.zeros((video_rows,), dtype=mx.int32),
    ))
    positions = mx.zeros((sequence, 3), dtype=mx.float32)
    timestep = mx.array([0.5], dtype=mx.float32)
    timestep_indices = mx.zeros((sequence,), dtype=mx.int32)

    expected = reference(video, audio, text, timestep, timestep_indices, tags, positions, video_idx, audio_idx, text_idx)
    mx.eval(*expected)
    del reference
    clear_mlx_cache()

    with streamed_dit_lease(str(path), cfg, bits=4, group_size=32) as streamed:
        tables = streamed.precompute_adaln(timestep)
        actual = streamed(
            video,
            audio,
            text,
            timestep,
            timestep_indices,
            tags,
            positions,
            video_idx,
            audio_idx,
            text_idx,
            modulation_tables=tables,
        )
        mx.eval(*actual)
        for got, want in zip(actual, expected):
            assert float(mx.max(mx.abs(got - want)).item()) == 0.0
