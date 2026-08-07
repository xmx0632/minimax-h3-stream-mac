from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache


def test_selective_group_roundtrip(tmp_path: Path):
    path = tmp_path / "tiny.safetensors"
    mx.save_safetensors(
        str(path),
        {
            "layer.0.weight": mx.arange(12, dtype=mx.float32).reshape(3, 4),
            "layer.1.weight": mx.arange(20, dtype=mx.float32).reshape(4, 5),
            "static.bias": mx.ones((3,), dtype=mx.bfloat16),
        },
    )
    store = MLXTensorStore(path)
    with store.lease(store.names_for_prefix("layer.0."), strip_prefix="layer.0.") as weights:
        assert set(weights) == {"weight"}
        assert weights["weight"].shape == (3, 4)
        assert float(weights["weight"][2, 3].item()) == 11.0
    clear_mlx_cache()


def test_missing_tensor_fails_before_load(tmp_path: Path):
    path = tmp_path / "tiny.safetensors"
    mx.save_safetensors(str(path), {"x": mx.ones((1,))})
    store = MLXTensorStore(path)
    with pytest.raises(Exception, match="missing"):
        store.load_group(["nope"])

