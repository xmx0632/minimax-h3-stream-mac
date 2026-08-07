from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten

from h3stream.mlx_blocks import make_quantized_transformer_block, transformer_block_lease
from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import RotaryPosEmbed3D


def tiny_config() -> DiTConfig:
    return DiTConfig(
        hidden_size=64,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        time_embed_dim=32,
        adaln_out_features=3 * 6 * 64,
        rope_inv_freq_len=2,
    )


def test_quantized_block_selective_reload_matches(tmp_path: Path):
    config = tiny_config()
    mx.random.seed(7)
    reference = make_quantized_transformer_block(config, bits=4, group_size=32)
    mx.eval(reference.parameters())

    x = mx.random.normal((1, 12, config.hidden_size)).astype(mx.bfloat16)
    temb = mx.random.normal((1, config.time_embed_dim)).astype(mx.bfloat16)
    modulation = reference.adaln_proj(temb)
    indices = mx.array([i % 3 for i in range(12)], dtype=mx.int32)
    positions = mx.zeros((12, 3), dtype=mx.float32)
    rotary = RotaryPosEmbed3D(config)(positions)
    expected = reference(x, modulation, indices, rotary)
    mx.eval(expected, *modulation)

    weights = {f"blocks.0.{name}": value for name, value in tree_flatten(reference.parameters())}
    path = tmp_path / "block.safetensors"
    mx.save_safetensors(str(path), weights)
    del reference, weights
    clear_mlx_cache()

    store = MLXTensorStore(path)
    with transformer_block_lease(
        store,
        0,
        config,
        bits=4,
        group_size=32,
        include_adaln=False,
    ) as loaded:
        actual = loaded(x, modulation, indices, rotary)
        mx.eval(actual)
        assert float(mx.max(mx.abs(actual - expected)).item()) == 0.0


def test_query_chunk_keeps_global_attention_result(tmp_path: Path):
    config = tiny_config()
    mx.random.seed(17)
    reference = make_quantized_transformer_block(config, bits=4, group_size=32)
    mx.eval(reference.parameters())
    weights = {f"blocks.0.{name}": value for name, value in tree_flatten(reference.parameters())}
    path = tmp_path / "chunked-block.safetensors"
    mx.save_safetensors(str(path), weights)

    x = mx.random.normal((1, 13, config.hidden_size)).astype(mx.bfloat16)
    temb = mx.random.normal((1, config.time_embed_dim)).astype(mx.bfloat16)
    modulation = reference.adaln_proj(temb)
    indices = mx.array([i % 3 for i in range(13)], dtype=mx.int32)
    positions = mx.random.normal((13, 3)).astype(mx.float32)
    rotary = RotaryPosEmbed3D(config)(positions)
    expected = reference(x, modulation, indices, rotary)
    mx.eval(expected, *modulation)

    store = MLXTensorStore(path)
    with transformer_block_lease(
        store,
        0,
        config,
        bits=4,
        group_size=32,
        include_adaln=False,
        query_chunk=3,
    ) as loaded:
        actual = loaded(x, modulation, indices, rotary)
        mx.eval(actual)
    assert float(mx.max(mx.abs(actual - expected)).item()) <= 2e-7
