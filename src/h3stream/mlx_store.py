"""Selective MLX loading over a monolithic safetensors file.

``mx.load`` creates file-backed lazy arrays. The important detail is object
lifetime: once an array has been evaluated, retaining the dictionary returned
by ``mx.load`` can retain its materialized buffer. This store deliberately
reopens the cheap header for each group, keeps only requested arrays, drops the
rest before evaluation, and exposes a lease that must end before the next
layer is loaded.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .safetensor_index import SafeTensorIndex


class MLXUnavailableError(RuntimeError):
    pass


class MLXWeightError(RuntimeError):
    pass


def _mlx():
    try:
        import mlx.core as mx
    except (ImportError, OSError) as exc:
        raise MLXUnavailableError("MLX is required; run scripts/install.command on Apple Silicon") from exc
    return mx


@dataclass(frozen=True, slots=True)
class MLXMemory:
    active_bytes: int
    cache_bytes: int
    peak_bytes: int


def mlx_memory() -> MLXMemory:
    mx = _mlx()
    metal = getattr(mx, "metal", None)
    if metal is None:
        return MLXMemory(0, 0, 0)
    return MLXMemory(
        int(metal.get_active_memory()),
        int(metal.get_cache_memory()),
        int(metal.get_peak_memory()),
    )


def clear_mlx_cache() -> None:
    mx = _mlx()
    gc.collect()
    mx.clear_cache()


class MLXTensorStore:
    """A header-indexed, one-group-at-a-time tensor source."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.index = SafeTensorIndex(self.path)

    def names_for_prefix(self, prefix: str) -> tuple[str, ...]:
        return tuple(name for name in self.index if name.startswith(prefix))

    def load_group(
        self,
        names: Iterable[str],
        *,
        strip_prefix: str = "",
        evaluate: bool = True,
    ) -> dict[str, Any]:
        mx = _mlx()
        requested = tuple(names)
        missing = [name for name in requested if name not in self.index]
        if missing:
            raise MLXWeightError(f"missing {len(missing)} tensors, e.g. {missing[:4]}")

        # Do not cache this mapping on self. See module docstring.
        mapped = mx.load(str(self.path))
        try:
            selected = {
                (name[len(strip_prefix) :] if strip_prefix and name.startswith(strip_prefix) else name): mapped[name]
                for name in requested
            }
        finally:
            del mapped
        if evaluate and selected:
            mx.eval(*selected.values())
        return selected

    @contextmanager
    def lease(
        self,
        names: Iterable[str],
        *,
        strip_prefix: str = "",
    ) -> Iterator[Mapping[str, Any]]:
        weights = self.load_group(names, strip_prefix=strip_prefix, evaluate=True)
        try:
            yield weights
        finally:
            weights.clear()
            del weights
            clear_mlx_cache()


class MLXBackend:
    """Adapter for :func:`h3stream.streaming.run_layer_sequence`."""

    def evaluate(self, value: Any) -> None:
        _mlx().eval(value)

    def clear_cache(self) -> None:
        clear_mlx_cache()


__all__ = [
    "MLXBackend",
    "MLXMemory",
    "MLXTensorStore",
    "MLXUnavailableError",
    "MLXWeightError",
    "clear_mlx_cache",
    "mlx_memory",
]

