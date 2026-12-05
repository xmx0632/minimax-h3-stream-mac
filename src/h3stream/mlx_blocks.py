"""Real MLX quantized DiT-block construction and selective weight leases."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Any, Iterator, Mapping

from .mlx_store import MLXTensorStore, MLXWeightError, clear_mlx_cache


CORE_SUFFIXES = (
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)


def _make_chunked_attention(config: Any, query_chunk: int):
    """Build checkpoint-compatible attention that slices only the Query axis.

    K/V remain complete for every slice, so this is still global attention and
    is not the spatially independent tiling that would break scene coherence.
    """

    if query_chunk <= 0:
        raise ValueError("query_chunk must be positive")
    import mlx.core as mx
    import mlx.nn as nn
    from minimax_h3_mlx.dit import apply_rotary

    class ChunkedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = config.num_attention_heads
            self.head_dim = config.attention_head_dim
            self.scale = self.head_dim**-0.5
            self.qkv_proj = nn.Linear(config.hidden_size, 3 * config.inner_dim, bias=False)
            self.q_norm = nn.RMSNorm(config.attention_head_dim, eps=config.qk_norm_eps)
            self.k_norm = nn.RMSNorm(config.attention_head_dim, eps=config.qk_norm_eps)
            self.out_proj = nn.Linear(config.inner_dim, config.hidden_size, bias=False)

        def __call__(self, x, rotary=None, mask=None):
            batch, sequence, _ = x.shape
            qkv = self.qkv_proj(x)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(batch, sequence, self.heads, self.head_dim)
            k = k.reshape(batch, sequence, self.heads, self.head_dim)
            v = v.reshape(batch, sequence, self.heads, self.head_dim)
            q = self.q_norm(q).transpose(0, 2, 1, 3)
            k = self.k_norm(k).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            if rotary is not None:
                q = apply_rotary(q, *rotary)
                k = apply_rotary(k, *rotary)

            pieces = []
            for start in range(0, sequence, query_chunk):
                end = min(start + query_chunk, sequence)
                query_mask = None if mask is None else mask[..., start:end, :]
                pieces.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, start:end], k, v, scale=self.scale, mask=query_mask
                    )
                )
            out = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=2)
            out = out.transpose(0, 2, 1, 3).reshape(batch, sequence, self.heads * self.head_dim)
            return self.out_proj(out.astype(x.dtype))

    return ChunkedAttention()


def make_quantized_transformer_block(
    config: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    query_chunk: int | None = None,
):
    """Construct one lazy block with the same packed MLX parameter structure."""

    try:
        import mlx.nn as nn
    except (ImportError, OSError) as exc:
        raise RuntimeError("MLX is required to construct a quantized H3 block") from exc
    from minimax_h3_mlx.dit import TransformerBlock

    block = TransformerBlock(config)
    if query_chunk is not None:
        block.attn = _make_chunked_attention(config, query_chunk)

    pruned = bool(getattr(config, "pruned_adaln", False))

    def predicate(path: str, module: Any):
        if not isinstance(module, nn.Linear):
            return False
        if path.endswith(CORE_SUFFIXES) or (path.endswith("adaln_proj.linear") and not pruned):
            return {"group_size": group_size, "bits": bits, "mode": "affine"}
        return False

    nn.quantize(block, group_size=group_size, bits=bits, mode="affine", class_predicate=predicate)
    return block


def block_tensor_names(store: MLXTensorStore, layer: int, *, include_adaln: bool) -> tuple[str, ...]:
    prefix = f"blocks.{layer}."
    names = store.names_for_prefix(prefix)
    if not names:
        raise MLXWeightError(f"no tensors found for DiT block {layer}")
    if include_adaln:
        return names
    return tuple(name for name in names if ".adaln_proj." not in name)


@contextmanager
def transformer_block_lease(
    store: MLXTensorStore,
    layer: int,
    config: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    include_adaln: bool = False,
    query_chunk: int | None = None,
    lora: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Materialize exactly one H3 block and release it at context exit.

    ``include_adaln=False`` is the denoising path: AdaLN is precomputed in a
    separate one-time pass, so those large weights must not be read per step.
    ``lora`` (full-model-path adapter map, see :mod:`h3stream.lora`) wraps the
    block's core projections with their side branches after the base loads.
    """

    from mlx.utils import tree_unflatten

    prefix = f"blocks.{layer}."
    names = block_tensor_names(store, layer, include_adaln=include_adaln)
    block = make_quantized_transformer_block(
        config,
        bits=bits,
        group_size=group_size,
        query_chunk=query_chunk,
    )
    if not include_adaln:
        # The denoising path consumes a precomputed modulation table. Dropping
        # this unused random module avoids retaining a large lazy init graph.
        block.adaln_proj = None
    weights = store.load_group(names, strip_prefix=prefix, evaluate=True)
    try:
        block.update(tree_unflatten(list(weights.items())))
        if lora:
            from .lora import attach_lora

            attach_lora(block, lora, prefix=prefix)
        yield block
    finally:
        del block
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


__all__ = [
    "CORE_SUFFIXES",
    "block_tensor_names",
    "make_quantized_transformer_block",
    "transformer_block_lease",
]
