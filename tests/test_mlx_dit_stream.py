from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten

from h3stream.mlx_blocks import make_quantized_transformer_block
from h3stream.mlx_dit_stream import precompute_adaln, run_streamed_blocks
from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import RotaryPosEmbed3D


def config() -> DiTConfig:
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


def test_streamed_adaln_and_core_match_reference(tmp_path: Path):
    cfg = config()
    mx.random.seed(9)
    block = make_quantized_transformer_block(cfg, bits=4, group_size=32)
    mx.eval(block.parameters())
    weights = {f"blocks.0.{name}": value for name, value in tree_flatten(block.parameters())}
    path = tmp_path / "dit.safetensors"
    mx.save_safetensors(str(path), weights)

    x = mx.random.normal((1, 10, cfg.hidden_size)).astype(mx.bfloat16)
    temb = mx.random.normal((2, cfg.time_embed_dim)).astype(mx.bfloat16)
    indices = mx.array([i % 6 for i in range(10)], dtype=mx.int32)
    rotary = RotaryPosEmbed3D(cfg)(mx.zeros((10, 3), dtype=mx.float32))
    modulation = block.adaln_proj(temb)
    expected = block(x, modulation, indices, rotary)
    mx.eval(expected)
    del block, weights
    clear_mlx_cache()

    store = MLXTensorStore(path)
    tables = precompute_adaln(store, cfg, temb, bits=4, group_size=32)
    actual = run_streamed_blocks(store, cfg, x, tables, indices, rotary, bits=4, group_size=32)
    mx.eval(actual)
    assert float(mx.max(mx.abs(actual - expected)).item()) == 0.0

