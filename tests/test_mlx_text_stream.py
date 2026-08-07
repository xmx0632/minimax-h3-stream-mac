from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten

from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache
from h3stream.mlx_text_stream import (
    TextConfig,
    build_rope,
    encode_token_ids,
    make_text_layer,
)


def config() -> TextConfig:
    return TextConfig(hidden=64, heads=4, kv_heads=2, head_dim=16, intermediate=128, layers=1, theta=10000.0, vocab_size=128)


def test_one_layer_streamed_text_matches_reference(tmp_path: Path):
    cfg = config()
    mx.random.seed(11)
    embed = mx.random.normal((cfg.vocab_size, cfg.hidden)).astype(mx.bfloat16)
    layer = make_text_layer(cfg, bits=4, group_size=32)
    mx.eval(layer.parameters(), embed)
    ids = [3, 7, 11, 5]
    x = embed[mx.array(ids)][None]
    import mlx.nn as nn

    mask = nn.MultiHeadAttention.create_additive_causal_mask(len(ids), dtype=mx.bfloat16)
    expected = layer(x, mask, build_rope(len(ids), cfg))
    mx.eval(expected)

    weights = {"model.embed_tokens.weight": embed}
    weights.update({f"model.layers.0.{name}": value for name, value in tree_flatten(layer.parameters())})
    path = tmp_path / "text.safetensors"
    mx.save_safetensors(str(path), weights)
    del layer, weights, embed
    clear_mlx_cache()

    actual = encode_token_ids(MLXTensorStore(path), ids, cfg=cfg, bits=4, group_size=32)
    mx.eval(actual)
    assert float(mx.max(mx.abs(actual - expected)).item()) == 0.0

