"""AdaLN-once and DiT-block-per-lease execution for the MLX backend."""

from __future__ import annotations

from contextlib import contextmanager
import gc
from typing import Any, Callable, Iterator, Mapping, Sequence

from mlx.utils import tree_unflatten

from .mlx_blocks import transformer_block_lease
from .mlx_store import MLXTensorStore, MLXWeightError, clear_mlx_cache, mlx_memory


Progress = Callable[[str, int, int, int], None]


def _mx():
    import mlx.core as mx

    return mx


def _adaln_names(store: MLXTensorStore, layer: int) -> tuple[str, ...]:
    prefix = f"blocks.{layer}.adaln_proj."
    names = store.names_for_prefix(prefix)
    if not names:
        raise MLXWeightError(f"no AdaLN tensors found for DiT block {layer}")
    return names


def _make_adaln_shell(config: Any, *, bits: int, group_size: int):
    """Construct only the projection needed for the one-time AdaLN pass."""

    import mlx.nn as nn
    from minimax_h3_mlx.dit import AdaLayerNormModulation

    class AdaLNShell(nn.Module):
        def __init__(self):
            super().__init__()
            self.adaln_proj = AdaLayerNormModulation(config)

    shell = AdaLNShell()

    if config.pruned_adaln:
        # The pruned AdaLN projection is 8-wide and dense; group-64 quantization of an
        # 8-column matrix has no whole group to encode.
        return shell

    def predicate(path: str, module: Any):
        if isinstance(module, nn.Linear) and path.endswith("adaln_proj.linear"):
            return {"group_size": group_size, "bits": bits, "mode": "affine"}
        return False

    nn.quantize(
        shell,
        group_size=group_size,
        bits=bits,
        mode="affine",
        class_predicate=predicate,
    )
    return shell


@contextmanager
def adaln_lease(
    store: MLXTensorStore,
    layer: int,
    config: Any,
    *,
    bits: int = 4,
    group_size: int = 64,
    lora: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    prefix = f"blocks.{layer}."
    block = _make_adaln_shell(config, bits=bits, group_size=group_size)
    weights = store.load_group(_adaln_names(store, layer), strip_prefix=prefix, evaluate=True)
    try:
        block.update(tree_unflatten(list(weights.items())))
        if lora:
            from .lora import attach_lora

            attach_lora(block, lora, prefix=prefix)
        yield block.adaln_proj
    finally:
        del block
        weights.clear()
        del weights
        gc.collect()
        clear_mlx_cache()


def precompute_adaln(
    store: MLXTensorStore,
    config: Any,
    timestep_embeddings: Any,
    *,
    num_layers: int | None = None,
    bits: int = 4,
    group_size: int = 64,
    progress: Progress | None = None,
    lora: Mapping[str, Any] | None = None,
) -> tuple[tuple[Any, ...], ...]:
    """Stream each AdaLN projection once and retain only its small output table."""

    mx = _mx()
    count = config.num_layers if num_layers is None else num_layers
    tables: list[tuple[Any, ...]] = []
    for layer in range(count):
        with adaln_lease(
            store, layer, config, bits=bits, group_size=group_size, lora=lora
        ) as projection:
            table = tuple(mx.stop_gradient(value) for value in projection(timestep_embeddings))
            mx.eval(*table)
        tables.append(table)
        if progress is not None:
            progress("adaln", layer + 1, count, mlx_memory().active_bytes)
    return tuple(tables)


def run_streamed_blocks(
    store: MLXTensorStore,
    config: Any,
    hidden: Any,
    modulation_tables: Sequence[Sequence[Any]],
    adaln_indices: Any,
    rotary: tuple[Any, Any],
    *,
    mask: Any | None = None,
    bits: int = 4,
    group_size: int = 64,
    query_chunk: int | None = None,
    progress: Progress | None = None,
    memory_limit_bytes: int | None = None,
    lora: Mapping[str, Any] | None = None,
) -> Any:
    """Run one full H3 denoising stack with one materialized block at a time."""

    mx = _mx()
    count = config.num_layers
    if len(modulation_tables) != count:
        raise ValueError(f"expected {count} AdaLN tables, got {len(modulation_tables)}")
    for layer in range(count):
        with transformer_block_lease(
            store,
            layer,
            config,
            bits=bits,
            group_size=group_size,
            include_adaln=False,
            query_chunk=query_chunk,
            lora=lora,
        ) as block:
            hidden = block(hidden, tuple(modulation_tables[layer]), adaln_indices, rotary, mask)
            mx.eval(hidden)
            hidden = mx.stop_gradient(hidden)
            mx.eval(hidden)
        active = mlx_memory().active_bytes
        if memory_limit_bytes is not None and active > memory_limit_bytes:
            raise MemoryError(
                f"MLX active memory exceeded the configured limit after block {layer}: "
                f"{active:,} > {memory_limit_bytes:,} bytes"
            )
        if progress is not None:
            progress("dit", layer + 1, count, active)
    return hidden


__all__ = ["adaln_lease", "precompute_adaln", "run_streamed_blocks"]
