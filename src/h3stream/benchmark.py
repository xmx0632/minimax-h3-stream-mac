"""Safe synthetic probes that exercise the planned shapes without model files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    backend: str
    sequence: int
    query_chunk: int
    linear_seconds: float
    attention_seconds: float
    peak_bytes: int | None
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_mps_probe(*, sequence: int = 1024, query_chunk: int = 128, full_h3_dims: bool = False) -> BenchmarkResult:
    """Run one bounded BF16 linear and query-chunked attention probe.

    The default stays small enough to be safe while checking the exact operation
    families. ``full_h3_dims`` uses H3's 5376 hidden / 56x128 attention dimensions
    and should only be selected deliberately.
    """

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("benchmark requires PyTorch; install h3-stream-mac[probe]") from exc
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if sequence < 1 or query_chunk < 1:
        raise ValueError("sequence and query_chunk must be positive")

    device = torch.device("mps")
    hidden = 5376 if full_h3_dims else 768
    heads = 56 if full_h3_dims else 8
    head_dim = 128 if full_h3_dims else 64
    inner = heads * head_dim
    notes: list[str] = []

    x = weight = projected = q = k = v = chunks = None
    try:
        x = torch.randn((1, sequence, hidden), device=device, dtype=torch.bfloat16)
        weight = torch.randn((inner, hidden), device=device, dtype=torch.bfloat16)
        torch.mps.synchronize()
        started = time.perf_counter()
        projected = F.linear(x, weight)
        torch.mps.synchronize()
        linear_seconds = time.perf_counter() - started

        q = projected.reshape(1, sequence, heads, head_dim).transpose(1, 2)
        k = q.clone()
        v = q.clone()
        outputs = []
        torch.mps.synchronize()
        started = time.perf_counter()
        for start in range(0, sequence, query_chunk):
            outputs.append(F.scaled_dot_product_attention(q[:, :, start : start + query_chunk], k, v))
        chunks = torch.cat(outputs, dim=2)
        torch.mps.synchronize()
        attention_seconds = time.perf_counter() - started
        peak = int(torch.mps.driver_allocated_memory()) if hasattr(torch.mps, "driver_allocated_memory") else None
        notes.append("This validates kernels and bounded allocation only; it is not an H3 quality test.")
        return BenchmarkResult("pytorch-mps", sequence, query_chunk, linear_seconds, attention_seconds, peak, tuple(notes))
    finally:
        del x, weight, projected, q, k, v, chunks
        gc.collect()
        try:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except Exception:
            pass

