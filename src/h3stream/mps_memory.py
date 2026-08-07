"""Conservative synchronization and cache cleanup helpers for PyTorch MPS."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
from typing import Iterator

import torch


@dataclass(frozen=True, slots=True)
class MPSMemoryStats:
    available: bool
    current_allocated: int
    driver_allocated: int
    recommended_max: int


def is_mps_available() -> bool:
    """Return whether this PyTorch build can currently execute on MPS."""

    try:
        return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    except (AttributeError, RuntimeError):
        return False


def mps_memory_stats() -> MPSMemoryStats:
    """Read allocator counters, or return zeros on a CPU-only host."""

    available = is_mps_available()
    if not available:
        return MPSMemoryStats(False, 0, 0, 0)
    return MPSMemoryStats(
        True,
        int(torch.mps.current_allocated_memory()),
        int(torch.mps.driver_allocated_memory()),
        int(torch.mps.recommended_max_memory()),
    )


def synchronize_mps() -> bool:
    """Wait for queued MPS work; return ``False`` when MPS is unavailable."""

    if not is_mps_available():
        return False
    torch.mps.synchronize()
    return True


def sync_and_release_mps(
    *,
    collect_python: bool = True,
    empty_cache: bool = True,
) -> MPSMemoryStats:
    """Synchronize work, collect dead tensors, and release unused MPS cache.

    Live tensor references cannot be freed by a helper function.  Callers must
    drop their weight/output references before invoking this function or before
    leaving :func:`mps_release_context`.
    """

    available = is_mps_available()
    if available:
        torch.mps.synchronize()
    if collect_python:
        gc.collect()
    if available and empty_cache:
        torch.mps.empty_cache()
        torch.mps.synchronize()
    return mps_memory_stats()


@contextmanager
def mps_release_context(
    *,
    collect_python: bool = True,
    empty_cache: bool = True,
) -> Iterator[None]:
    """Always synchronize and clean unused MPS allocations on scope exit.

    The context is safe on CPU-only systems and also runs after an exception.
    Delete large local tensor references before the scope exits if they should
    become eligible for allocator release.
    """

    try:
        yield
    finally:
        sync_and_release_mps(collect_python=collect_python, empty_cache=empty_cache)


# Friendly aliases for runner code.
mps_memory_scope = mps_release_context
release_mps_cache = sync_and_release_mps


__all__ = [
    "MPSMemoryStats",
    "is_mps_available",
    "mps_memory_scope",
    "mps_memory_stats",
    "mps_release_context",
    "release_mps_cache",
    "sync_and_release_mps",
    "synchronize_mps",
]
