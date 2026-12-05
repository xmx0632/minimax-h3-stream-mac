#!/usr/bin/env python
"""Compare the MLX vision tower port against the torch reference .npz.

Run in the stream venv after ``verify_vision_reference.py`` (ComfyUI venv) wrote the reference:

    .venv/bin/python scripts/compare_vision_port.py --reference ../vision-reference.npz \
        --tower ../models/vision_tower.safetensors

Prints per-output max-abs / relative errors and exits non-zero past tolerance.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


def compare(name: str, ours: np.ndarray, ref: np.ndarray, tolerance: float) -> bool:
    if ours.shape != ref.shape:
        print(f"{name}: SHAPE MISMATCH ours {ours.shape} vs ref {ref.shape}")
        return False
    diff = np.abs(ours.astype(np.float64) - ref.astype(np.float64))
    scale = max(float(np.abs(ref).max()), 1e-9)
    max_abs = float(diff.max())
    print(
        f"{name}: max|diff| {max_abs:.6f}  (ref range [{ref.min():.3f}, {ref.max():.3f}], "
        f"rel {max_abs / scale:.2e})"
    )
    return max_abs / scale <= tolerance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("../vision-reference.npz"))
    parser.add_argument("--tower", type=Path, default=Path("../models/vision_tower.safetensors"))
    parser.add_argument("--tolerance", type=float, default=5e-3,
                        help="relative tolerance for the fp32 tower against the fp32 torch run")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()

    import mlx.core as mx
    from minimax_h3_mlx.vision import load_vision_tower

    with np.load(args.reference, allow_pickle=False) as data:
        patches = data["patches"]
        grids = data["grids"]
        expected = {key: data[key] for key in data.files if key not in ("patches", "grids")}

    tower = load_vision_tower(str(args.tower), dtype=getattr(mx, args.dtype))
    merged, deepstack = tower(mx.array(patches).astype(getattr(mx, args.dtype)), grids)
    mx.eval(merged, *deepstack)

    ok = True
    ok &= compare("merged", np.array(merged.astype(mx.float32)), expected["merged"], args.tolerance)
    for index, feature in enumerate(deepstack):
        ok &= compare(
            f"deepstack_{index}",
            np.array(feature.astype(mx.float32)),
            expected[f"deepstack_{index}"],
            args.tolerance,
        )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
