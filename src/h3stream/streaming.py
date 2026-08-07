"""Backend-neutral lifecycle primitives for real layer-at-a-time execution."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Protocol, Sequence


class ReleasableBackend(Protocol):
    def evaluate(self, value: Any) -> None: ...
    def clear_cache(self) -> None: ...


@dataclass(frozen=True, slots=True)
class LayerTiming:
    name: str
    load_seconds: float
    compute_seconds: float
    release_seconds: float


class StreamingExecutionError(RuntimeError):
    pass


@contextmanager
def loaded_layer(
    name: str,
    loader: Callable[[str], Any],
    backend: ReleasableBackend,
) -> Iterator[tuple[Any, list[float]]]:
    """Load one layer and guarantee evaluation/cache release on every exit."""

    started = time.perf_counter()
    layer = loader(name)
    marks = [time.perf_counter() - started, 0.0, 0.0]
    try:
        yield layer, marks
    finally:
        release_started = time.perf_counter()
        try:
            del layer
            gc.collect()
            backend.clear_cache()
        finally:
            marks[2] = time.perf_counter() - release_started


def run_layer_sequence(
    hidden: Any,
    layer_names: Sequence[str],
    *,
    loader: Callable[[str], Any],
    forward: Callable[[Any, Any, str], Any],
    backend: ReleasableBackend,
    checkpoint: Callable[[str, Any], None] | None = None,
) -> tuple[Any, tuple[LayerTiming, ...]]:
    """Execute a sequential stack while never retaining two layer objects."""

    timings: list[LayerTiming] = []
    for name in layer_names:
        marks: list[float]
        with loaded_layer(name, loader, backend) as (layer, marks):
            compute_started = time.perf_counter()
            hidden = forward(layer, hidden, name)
            backend.evaluate(hidden)
            marks[1] = time.perf_counter() - compute_started
            if checkpoint is not None:
                checkpoint(name, hidden)
        # A ``with ... as layer`` target remains bound after context exit. Drop
        # that caller-side reference before loading the next layer.
        del layer
        timings.append(LayerTiming(name, marks[0], marks[1], marks[2]))
    return hidden, tuple(timings)


class NoopBackend:
    """Test backend used by the dependency-free dry run."""

    def evaluate(self, value: Any) -> None:
        return None

    def clear_cache(self) -> None:
        gc.collect()
