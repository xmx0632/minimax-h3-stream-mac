"""Tests for the runtime LoRA side branch (``h3stream.lora``)."""

from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten

from h3stream.config import H3Request
from h3stream.lora import (
    LoraError,
    LoraPair,
    LoRALinear,
    _linear_dims,
    attach_lora,
    audit_lora_adapters,
    load_lora_adapters,
    verify_lora_targets,
)
from h3stream.mlx_blocks import transformer_block_lease
from h3stream.mlx_dit_stream import adaln_lease
from h3stream.mlx_store import MLXTensorStore, clear_mlx_cache
from minimax_h3_mlx.config import DiTConfig
from minimax_h3_mlx.dit import RotaryPosEmbed3D


def tiny_config(**overrides) -> DiTConfig:
    base = dict(
        hidden_size=64,
        num_layers=1,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        time_embed_dim=32,
        adaln_out_features=3 * 6 * 64,
        rope_inv_freq_len=2,
    )
    base.update(overrides)
    return DiTConfig(**base)


def make_pair(out_features: int, in_features: int, rank: int = 4, *, zero: bool = False):
    a = mx.zeros((rank, in_features), dtype=mx.bfloat16)
    if not zero:
        a = mx.random.normal((rank, in_features)).astype(mx.bfloat16)
    b = mx.random.normal((out_features, rank)).astype(mx.bfloat16)
    if zero:
        b = mx.zeros_like(b)
    return LoraPair(a=a, b=b, scale=1.0)


def core_adapter_keys(layer: int) -> list[str]:
    return [
        f"blocks.{layer}.attn.qkv_proj",
        f"blocks.{layer}.attn.out_proj",
        f"blocks.{layer}.mlp.fc1",
        f"blocks.{layer}.mlp.fc2",
    ]


# --- loader --------------------------------------------------------------------


def test_load_lora_adapters_roundtrip(tmp_path: Path):
    pair = make_pair(32, 64)
    source = {
        "blocks.0.attn.qkv_proj.lora_A.weight": pair.a,
        "blocks.0.attn.qkv_proj.lora_B.weight": pair.b,
    }
    path = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(path), source)

    adapters = load_lora_adapters(path)
    assert set(adapters) == {"blocks.0.attn.qkv_proj"}
    loaded = adapters["blocks.0.attn.qkv_proj"]
    assert loaded.a.dtype == mx.bfloat16
    assert tuple(loaded.a.shape) == (4, 64)
    assert tuple(loaded.b.shape) == (32, 4)
    assert loaded.scale == 1.0
    assert float(mx.abs(loaded.a - pair.a).max()) == 0.0


def test_load_lora_adapters_applies_strength(tmp_path: Path):
    pair = make_pair(32, 64)
    path = tmp_path / "lora.safetensors"
    mx.save_safetensors(
        str(path),
        {"m.lora_A.weight": pair.a, "m.lora_B.weight": pair.b},
    )
    assert load_lora_adapters(path, strength=0.5)["m"].scale == 0.5


def test_load_lora_adapters_rejects_unpaired_matrices(tmp_path: Path):
    path = tmp_path / "half.safetensors"
    mx.save_safetensors(str(path), {"m.lora_A.weight": make_pair(8, 8).a})
    with pytest.raises(LoraError, match="unpaired"):
        load_lora_adapters(path)


def test_load_lora_adapters_rejects_unexpected_tensors(tmp_path: Path):
    pair = make_pair(8, 8)
    payload = {"m.lora_A.weight": pair.a, "m.lora_B.weight": pair.b, "m.weight": pair.a}
    path = tmp_path / "extra.safetensors"
    mx.save_safetensors(str(path), payload)
    with pytest.raises(LoraError, match="unexpected"):
        load_lora_adapters(path)


def test_load_lora_adapters_rejects_rank_mismatch(tmp_path: Path):
    payload = {
        "m.lora_A.weight": mx.zeros((4, 16), dtype=mx.bfloat16),
        "m.lora_B.weight": mx.zeros((8, 5), dtype=mx.bfloat16),
    }
    path = tmp_path / "rank.safetensors"
    mx.save_safetensors(str(path), payload)
    with pytest.raises(LoraError, match="rank mismatch"):
        load_lora_adapters(path)


def test_load_lora_adapters_rejects_bad_strength(tmp_path: Path):
    path = tmp_path / "lora.safetensors"
    pair = make_pair(8, 8)
    mx.save_safetensors(
        str(path), {"m.lora_A.weight": pair.a, "m.lora_B.weight": pair.b}
    )
    for bad in (0.0, -1.0, 2.5):
        with pytest.raises(LoraError, match="strength"):
            load_lora_adapters(path, strength=bad)


def test_load_lora_adapters_rejects_missing_file(tmp_path: Path):
    with pytest.raises(LoraError, match="not found"):
        load_lora_adapters(tmp_path / "absent.safetensors")


# --- dims, wrapper math --------------------------------------------------------


def test_linear_dims_for_dense_and_quantized():
    dense = nn.Linear(12, 34)
    assert _linear_dims(dense) == (12, 34)
    quantized = nn.QuantizedLinear(64, 32, group_size=32, bits=4)
    assert _linear_dims(quantized) == (64, 32)


def test_wrapper_formula_exact_in_fp32():
    mx.random.seed(3)
    base = nn.Linear(64, 32)
    mx.eval(base.weight, base.bias)
    pair = LoraPair(
        a=mx.random.normal((4, 64)),
        b=mx.random.normal((32, 4)),
        scale=1.0,
    )
    x = mx.random.normal((2, 5, 64))
    wrapped = LoRALinear(base, pair)
    expected = base(x) + (x @ pair.a.T) @ pair.b.T
    assert float(mx.abs(wrapped(x) - expected).max()) == 0.0


def test_wrapper_strength_scales_delta():
    mx.random.seed(5)
    base = nn.Linear(64, 32)
    mx.eval(base.weight, base.bias)
    a, b = mx.random.normal((4, 64)), mx.random.normal((32, 4))
    x = mx.random.normal((3, 64))
    full = LoRALinear(base, LoraPair(a=a, b=b, scale=1.0))(x)
    half = LoRALinear(base, LoraPair(a=a, b=b, scale=0.5))(x)
    expected_half = base(x) + 0.5 * ((x @ a.T) @ b.T)
    assert float(mx.abs(half - expected_half).max()) < 1e-5


def test_wrapper_delegates_scales_for_param_dtype():
    quantized = nn.QuantizedLinear(64, 32, group_size=32, bits=4)
    mx.eval(quantized.scales)
    wrapped = LoRALinear(quantized, make_pair(32, 64))
    assert wrapped.scales is quantized.scales
    assert _linear_dims(wrapped) == (64, 32)


# --- attach walk ---------------------------------------------------------------


def test_attach_lora_wraps_only_prefixed_targets():
    config = tiny_config()
    block = nn.Module()
    from minimax_h3_mlx.dit import TokenRefinerBlock

    block.body = TokenRefinerBlock(config)
    adapters = {"token_refiner.blocks.0.mlp.fc1": make_pair(2 * config.ffn_hidden_size, config.hidden_size)}
    wrapped = attach_lora(block.body, adapters, prefix="token_refiner.blocks.0.")
    assert wrapped == 1
    assert isinstance(block.body.mlp.fc1, LoRALinear)
    assert not isinstance(block.body.mlp.fc2, LoRALinear)


def test_attach_lora_treats_wrappers_as_leaves():
    config = tiny_config()
    from minimax_h3_mlx.dit import TokenRefinerBlock

    block = TokenRefinerBlock(config)
    adapters = {
        "blocks.0.attn.qkv_proj": make_pair(3 * config.inner_dim, config.hidden_size),
        "blocks.0.attn.out_proj": make_pair(config.hidden_size, config.inner_dim),
        "blocks.0.mlp.fc1": make_pair(2 * config.ffn_hidden_size, config.hidden_size),
        "blocks.0.mlp.fc2": make_pair(config.hidden_size, config.ffn_hidden_size),
    }
    assert attach_lora(block, adapters, prefix="blocks.0.") == 4
    # A second pass must not descend into wrappers and double-wrap the base.
    assert attach_lora(block, adapters, prefix="blocks.0.") == 0
    assert isinstance(block.attn.qkv_proj, LoRALinear)
    assert not isinstance(block.attn.qkv_proj.base, LoRALinear)


def test_attach_lora_rejects_shape_mismatch():
    config = tiny_config()
    from minimax_h3_mlx.dit import TokenRefinerBlock

    block = TokenRefinerBlock(config)
    adapters = {"blocks.0.attn.qkv_proj": make_pair(7, 7)}
    with pytest.raises(LoraError, match="shape mismatch"):
        attach_lora(block, adapters, prefix="blocks.0.")


def test_attach_lora_requires_dotted_prefix():
    block = nn.Linear(4, 4)
    with pytest.raises(LoraError, match="prefix"):
        attach_lora(block, {"m": make_pair(4, 4)}, prefix="blocks.0")


def test_attach_lora_empty_map_is_noop():
    block = nn.Linear(4, 4)
    assert attach_lora(block, {}) == 0


# --- audit and target verification ---------------------------------------------


def audit_fixture(num_layers: int = 2, refiner_layers: int = 1) -> dict[str, LoraPair]:
    keys = ["final_layer.adaln_proj.linear"]
    for layer in range(num_layers):
        keys.extend(core_adapter_keys(layer))
        keys.append(f"blocks.{layer}.adaln_proj.linear")
    for layer in range(refiner_layers):
        keys.extend(f"token_refiner.blocks.{layer}.{suffix}" for suffix in
                    ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"))
    return {key: make_pair(8, 8) for key in keys}


def test_audit_accepts_exact_multiset():
    config = tiny_config(num_layers=2, token_refiner_num_layers=1)
    summary = audit_lora_adapters(audit_fixture(), config)
    assert summary == {
        "blocks_core": 8,
        "blocks_adaln": 2,
        "final_adaln": 1,
        "token_refiner": 4,
        "total": 15,
    }


def test_audit_rejects_missing_and_unknown_modules():
    config = tiny_config(num_layers=2, token_refiner_num_layers=1)
    complete = audit_fixture()
    del complete["blocks.1.mlp.fc2"]
    with pytest.raises(LoraError, match="audit failed"):
        audit_lora_adapters(complete, config)
    stray = dict(audit_fixture())
    stray["blocks.0.attn.typo_proj"] = make_pair(8, 8)
    with pytest.raises(LoraError, match="audit failed"):
        audit_lora_adapters(stray, config)


def test_verify_lora_targets_checks_base_tensors():
    names = {f"blocks.0.attn.qkv_proj.{suffix}" for suffix in ("weight", "scales", "biases")}
    names.add("blocks.0.mlp.fc1.weight")  # dense form
    adapters = {
        "blocks.0.attn.qkv_proj": make_pair(8, 8),
        "blocks.0.mlp.fc1": make_pair(8, 8),
    }
    verify_lora_targets(names, adapters)  # both dense and quantized bases pass
    adapters["blocks.9.mlp.fc2"] = make_pair(8, 8)
    with pytest.raises(LoraError, match="no matching base tensors"):
        verify_lora_targets(names, adapters)


# --- integration through the streaming leases ----------------------------------


def write_block_checkpoint(tmp_path: Path, config: DiTConfig) -> Path:
    mx.random.seed(11)
    reference = __import__(
        "h3stream.mlx_blocks", fromlist=["make_quantized_transformer_block"]
    ).make_quantized_transformer_block(config, bits=4, group_size=32)
    mx.eval(reference.parameters())
    weights = {f"blocks.0.{name}": value for name, value in tree_flatten(reference.parameters())}
    path = tmp_path / "block.safetensors"
    mx.save_safetensors(str(path), weights)
    return path


def block_inputs(config: DiTConfig):
    x = mx.random.normal((1, 12, config.hidden_size)).astype(mx.bfloat16)
    temb = mx.random.normal((1, config.time_embed_dim)).astype(mx.bfloat16)
    indices = mx.array([i % 3 for i in range(12)], dtype=mx.int32)
    rotary = RotaryPosEmbed3D(config)(mx.zeros((12, 3), dtype=mx.float32))
    return x, temb, indices, rotary


def test_block_lease_zero_adapter_is_bitwise_neutral(tmp_path: Path):
    config = tiny_config()
    store = MLXTensorStore(write_block_checkpoint(tmp_path, config))
    x, temb, indices, rotary = block_inputs(config)
    zero_adapters = {
        "blocks.0.attn.qkv_proj": make_pair(3 * config.inner_dim, config.hidden_size, zero=True),
        "blocks.0.attn.out_proj": make_pair(config.hidden_size, config.inner_dim, zero=True),
        "blocks.0.mlp.fc1": make_pair(2 * config.ffn_hidden_size, config.hidden_size, zero=True),
        "blocks.0.mlp.fc2": make_pair(config.hidden_size, config.ffn_hidden_size, zero=True),
    }
    with adaln_lease(store, 0, config, bits=4, group_size=32) as projection:
        modulation = projection(temb)
        mx.eval(*modulation)
    with transformer_block_lease(store, 0, config, bits=4, group_size=32) as plain:
        expected = plain(x, modulation, indices, rotary)
    with transformer_block_lease(
        store, 0, config, bits=4, group_size=32, lora=zero_adapters
    ) as wrapped:
        assert isinstance(wrapped.attn.qkv_proj, LoRALinear)
        actual = wrapped(x, modulation, indices, rotary)
    mx.eval(expected, actual)
    assert float(mx.abs(actual - expected).max()) == 0.0
    clear_mlx_cache()


def test_block_lease_adapter_changes_output(tmp_path: Path):
    config = tiny_config()
    store = MLXTensorStore(write_block_checkpoint(tmp_path, config))
    x, temb, indices, rotary = block_inputs(config)
    adapters = {
        "blocks.0.attn.qkv_proj": make_pair(3 * config.inner_dim, config.hidden_size),
        "blocks.0.attn.out_proj": make_pair(config.hidden_size, config.inner_dim),
        "blocks.0.mlp.fc1": make_pair(2 * config.ffn_hidden_size, config.hidden_size),
        "blocks.0.mlp.fc2": make_pair(config.hidden_size, config.ffn_hidden_size),
    }
    with adaln_lease(store, 0, config, bits=4, group_size=32) as projection:
        modulation = projection(temb)
        mx.eval(*modulation)
    with transformer_block_lease(store, 0, config, bits=4, group_size=32) as plain:
        plain_out = plain(x, modulation, indices, rotary)
    with transformer_block_lease(
        store, 0, config, bits=4, group_size=32, lora=adapters
    ) as wrapped:
        lora_out = wrapped(x, modulation, indices, rotary)
    mx.eval(plain_out, lora_out)
    assert float(mx.abs(lora_out - plain_out).max()) > 0.0
    assert bool(mx.isfinite(lora_out).all())
    clear_mlx_cache()


def test_adaln_lease_with_lora(tmp_path: Path):
    config = tiny_config()
    path = write_block_checkpoint(tmp_path, config)
    store = MLXTensorStore(path)
    temb = mx.random.normal((2, config.time_embed_dim)).astype(mx.bfloat16)
    zero = {
        "blocks.0.adaln_proj.linear": make_pair(
            config.adaln_out_features, config.time_embed_dim, zero=True
        )
    }
    real = {
        "blocks.0.adaln_proj.linear": LoraPair(
            a=mx.random.normal((4, config.time_embed_dim)).astype(mx.bfloat16),
            b=mx.random.normal((config.adaln_out_features, 4)).astype(mx.bfloat16),
            scale=1.0,
        )
    }
    with adaln_lease(store, 0, config, bits=4, group_size=32) as plain:
        plain_table = tuple(plain(temb))
    with adaln_lease(store, 0, config, bits=4, group_size=32, lora=zero) as wrapped:
        assert isinstance(wrapped.linear, LoRALinear)
        zero_table = tuple(wrapped(temb))
    with adaln_lease(store, 0, config, bits=4, group_size=32, lora=real) as wrapped:
        real_table = tuple(wrapped(temb))
    mx.eval(*plain_table, *zero_table, *real_table)
    for a, b in zip(plain_table, zero_table):
        assert float(mx.abs(a - b).max()) == 0.0
    moved = [float(mx.abs(a - b).max()) for a, b in zip(plain_table, real_table)]
    assert max(moved) > 0.0
    clear_mlx_cache()


# --- request plumbing ----------------------------------------------------------


def test_request_carries_lora_fields():
    request = H3Request(prompt="p", lora="models/turbo_lora.safetensors", lora_strength=1.0)
    assert request.lora == "models/turbo_lora.safetensors"
    payload = request.as_dict()
    assert payload["lora"] == request.lora and payload["lora_strength"] == 1.0
    with pytest.raises(ValueError):
        H3Request(prompt="p", lora_strength=0.0)
    with pytest.raises(ValueError):
        H3Request(prompt="p", lora_strength=3.0)


def test_cli_maps_lora_flags():
    from h3stream.cli import _request_from_args, build_parser

    args = build_parser().parse_args(
        [
            "generate",
            "--lora",
            "models/turbo_lora.safetensors",
            "--lora-strength",
            "0.9",
        ]
    )
    request = _request_from_args(args)
    assert request.lora == "models/turbo_lora.safetensors"
    assert request.lora_strength == 0.9
