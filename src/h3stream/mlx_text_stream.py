"""Text-only Qwen3-VL conditioner with one quantized layer resident at a time.

H3 reads the unnormalized hidden state after layer 50. For T2V there is no
vision tower and Qwen3-VL M-RoPE collapses to ordinary one-dimensional RoPE.
This module intentionally implements only that narrow, memory-saving path.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import math
from pathlib import Path
from typing import Any, Callable, Iterator

from mlx.utils import tree_unflatten

from .mlx_store import MLXTensorStore, MLXWeightError, clear_mlx_cache, mlx_memory


@dataclass(frozen=True, slots=True)
class TextConfig:
    hidden: int = 5120
    heads: int = 64
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 25600
    layers: int = 50
    theta: float = 5_000_000.0
    eps: float = 1e-6
    vocab_size: int = 151936


def _mx_nn():
    import mlx.core as mx
    import mlx.nn as nn

    return mx, nn


class _Attention:
    def __new__(cls, cfg: TextConfig, *, bits: int, group_size: int):
        _mx, nn = _mx_nn()

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.QuantizedLinear(cfg.hidden, cfg.heads * cfg.head_dim, bias=False, group_size=group_size, bits=bits)
                self.k_proj = nn.QuantizedLinear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False, group_size=group_size, bits=bits)
                self.v_proj = nn.QuantizedLinear(cfg.hidden, cfg.kv_heads * cfg.head_dim, bias=False, group_size=group_size, bits=bits)
                self.o_proj = nn.QuantizedLinear(cfg.heads * cfg.head_dim, cfg.hidden, bias=False, group_size=group_size, bits=bits)
                self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
                self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)

        return Attention()


class _MLP:
    def __new__(cls, cfg: TextConfig, *, bits: int, group_size: int):
        _mx, nn = _mx_nn()

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.QuantizedLinear(cfg.hidden, cfg.intermediate, bias=False, group_size=group_size, bits=bits)
                self.up_proj = nn.QuantizedLinear(cfg.hidden, cfg.intermediate, bias=False, group_size=group_size, bits=bits)
                self.down_proj = nn.QuantizedLinear(cfg.intermediate, cfg.hidden, bias=False, group_size=group_size, bits=bits)

        return MLP()


def make_text_layer(cfg: TextConfig, *, bits: int = 4, group_size: int = 64):
    mx, nn = _mx_nn()

    class TextLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
            self.post_attention_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
            self.self_attn = _Attention(cfg, bits=bits, group_size=group_size)
            self.mlp = _MLP(cfg, bits=bits, group_size=group_size)

        @staticmethod
        def _norm(x, norm):
            # ddalcu's validated path casts norm weights to fp32, then returns to
            # bf16 at each quantized projection boundary.
            return mx.fast.rms_norm(x, norm.weight.astype(mx.float32), cfg.eps)

        def __call__(self, x, mask, rope):
            seq = x.shape[1]
            xn = self._norm(x, self.input_layernorm).astype(mx.bfloat16)
            q = self.self_attn.q_proj(xn).reshape(1, seq, cfg.heads, cfg.head_dim)
            k = self.self_attn.k_proj(xn).reshape(1, seq, cfg.kv_heads, cfg.head_dim)
            v = self.self_attn.v_proj(xn).reshape(1, seq, cfg.kv_heads, cfg.head_dim)
            q = self._norm(q, self.self_attn.q_norm).transpose(0, 2, 1, 3)
            k = self._norm(k, self.self_attn.k_norm).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            q = apply_rope_half(q, *rope)
            k = apply_rope_half(k, *rope)
            attn = mx.fast.scaled_dot_product_attention(
                q.astype(mx.bfloat16),
                k.astype(mx.bfloat16),
                v.astype(mx.bfloat16),
                scale=cfg.head_dim**-0.5,
                mask=mask,
            )
            attn = attn.transpose(0, 2, 1, 3).reshape(1, seq, cfg.heads * cfg.head_dim)
            hidden = x + self.self_attn.o_proj(attn.astype(mx.bfloat16))
            hn = self._norm(hidden, self.post_attention_layernorm).astype(mx.bfloat16)
            mlp = nn.silu(self.mlp.gate_proj(hn)) * self.mlp.up_proj(hn)
            return hidden + self.mlp.down_proj(mlp.astype(mx.bfloat16))

    return TextLayer()


def build_rope(sequence: int, cfg: TextConfig, *, dtype=None):
    mx, _nn = _mx_nn()
    dtype = mx.bfloat16 if dtype is None else dtype
    half = cfg.head_dim // 2
    positions = mx.arange(sequence, dtype=mx.float32)[:, None]
    dimensions = mx.arange(half, dtype=mx.float32)[None, :]
    inv = mx.power(mx.array(cfg.theta, dtype=mx.float32), -(2.0 * dimensions / cfg.head_dim))
    angles = positions * inv
    return mx.cos(angles).astype(dtype)[None, None], mx.sin(angles).astype(dtype)[None, None]


def apply_rope_half(x, cos, sin):
    mx, _nn = _mx_nn()
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return mx.concatenate((x1 * cos - x2 * sin, x2 * cos + x1 * sin), axis=-1)


@contextmanager
def text_layer_lease(
    store: MLXTensorStore,
    layer: int,
    cfg: TextConfig,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> Iterator[Any]:
    prefix = f"model.layers.{layer}."
    names = store.names_for_prefix(prefix)
    if not names:
        raise MLXWeightError(f"no tensors found for text layer {layer}")
    module = make_text_layer(cfg, bits=bits, group_size=group_size)
    weights = store.load_group(names, strip_prefix=prefix, evaluate=True)
    try:
        module.update(tree_unflatten(list(weights.items())))
        yield module
    finally:
        del module
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


def embed_token_ids(store: MLXTensorStore, token_ids: list[int] | tuple[int, ...]):
    mx, _nn = _mx_nn()
    if not token_ids:
        raise ValueError("the prompt produced no tokens")
    name = "model.embed_tokens.weight"
    weights = store.load_group([name], evaluate=False)
    try:
        table = weights[name]
        ids = mx.array(token_ids, dtype=mx.int32)
        hidden = table[ids][None].astype(mx.bfloat16)
        mx.eval(hidden)
        hidden = mx.stop_gradient(hidden)
        mx.eval(hidden)
    finally:
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()
    return hidden


def encode_token_ids(
    store: MLXTensorStore,
    token_ids: list[int] | tuple[int, ...],
    *,
    cfg: TextConfig | None = None,
    bits: int = 4,
    group_size: int = 64,
    progress: Callable[[str, int, int, int], None] | None = None,
    memory_limit_bytes: int | None = None,
    inputs_embeds=None,
    rope_tables=None,
    deepstack_embeds: list | None = None,
    image_rows=None,
):
    """Return H3's unnormalized layer-50 text conditioning.

    The optional arguments carry the FL2VA vision path and default to the plain T2V behavior:
    ``inputs_embeds`` replaces the embedding lookup (vision embeddings spliced into image-pad
    rows), ``rope_tables`` replaces the 1-D RoPE (3-D M-RoPE cos/sin), and ``deepstack_embeds``
    are added at ``image_rows`` after the first ``len(deepstack_embeds)`` layers.
    """

    mx, nn = _mx_nn()
    cfg = cfg or TextConfig()
    hidden = embed_token_ids(store, token_ids) if inputs_embeds is None else inputs_embeds
    rope = build_rope(len(token_ids), cfg) if rope_tables is None else rope_tables
    mask = nn.MultiHeadAttention.create_additive_causal_mask(len(token_ids), dtype=mx.bfloat16)
    for layer in range(cfg.layers):
        with text_layer_lease(store, layer, cfg, bits=bits, group_size=group_size) as module:
            hidden = module(hidden, mask, rope)
            if deepstack_embeds is not None and layer < len(deepstack_embeds):
                hidden = hidden.at[0, image_rows].add(deepstack_embeds[layer])
            mx.eval(hidden)
            hidden = mx.stop_gradient(hidden)
            mx.eval(hidden)
        active = mlx_memory().active_bytes
        if memory_limit_bytes is not None and active > memory_limit_bytes:
            raise MemoryError(
                f"MLX active memory exceeded the limit after text layer {layer}: "
                f"{active:,} > {memory_limit_bytes:,} bytes"
            )
        if progress is not None:
            progress("text", layer + 1, cfg.layers, active)
    return hidden


def tokenize_prompt(tokenizer_json: str | Path, prompt: str) -> list[int]:
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be non-empty")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("tokenization requires the 'tokenizers' package from the runtime extra") from exc
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    return list(tokenizer.encode(prompt, add_special_tokens=False).ids)


__all__ = [
    "TextConfig",
    "apply_rope_half",
    "build_rope",
    "embed_token_ids",
    "encode_token_ids",
    "make_text_layer",
    "text_layer_lease",
    "tokenize_prompt",
]

