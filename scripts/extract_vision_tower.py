#!/usr/bin/env python
"""Copy the Qwen3-VL vision tower out of the serving ComfyUI text-encoder checkpoint.

The pinned ``text_encoder.safetensors`` of this project is the text-only subset and carries no
vision weights. The tower the released FL2VA model actually uses lives in the *production*
ComfyUI environment's nvfp4/awq text encoder, where it survived as plain BF16 dense tensors
(everything else in that file is quantized; the ``visual.*`` subtree is not).

This script reads that file **read-only** and writes ``visual.*`` verbatim into a new
safetensors next to the other local models. Nothing in the source environment is modified.

Usage:
    .venv/bin/python scripts/extract_vision_tower.py \
        --source /path/to/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
        --output ../models/vision_tower.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

NP_DTYPES = {"BF16": (np.dtype("<u2"), 2), "F16": (np.dtype("<f2"), 2), "F32": (np.dtype("<f4"), 4)}


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(length)), 8 + length


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "/Volumes/macextpro/llm-model/h3-flex-verify/ComfyUI/models/text_encoders/"
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        ),
        help="the serving ComfyUI text-encoder safetensors (read-only)",
    )
    parser.add_argument("--output", type=Path, default=Path("../models/vision_tower.safetensors"))
    args = parser.parse_args()

    header, data_start = read_header(args.source)
    visual = {name: info for name, info in header.items() if name.startswith("visual.")}
    if not visual:
        print(f"no visual.* tensors in {args.source}", file=sys.stderr)
        return 2
    bad = [info.get("dtype") for info in visual.values() if info.get("dtype") not in NP_DTYPES]
    if bad:
        print(f"unexpected non-dense dtype in visual.* subtree: {bad[:3]}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = sum(info["data_offsets"][1] - info["data_offsets"][0] for info in visual.values())

    import mlx.core as mx

    source = np.memmap(args.source, dtype=np.uint8, mode="r")
    tensors: dict[str, mx.array] = {}
    for name, info in sorted(visual.items()):
        lo, hi = info["data_offsets"]
        raw = np.asarray(source[data_start + lo : data_start + hi])
        np_dtype, _ = NP_DTYPES[info["dtype"]]
        array = raw.view(np_dtype).reshape(info["shape"])
        if info["dtype"] == "BF16":
            # numpy has no bfloat16: widen the bits to float32, let MLX narrow them back.
            array = (array.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = mx.array(array).astype(mx.bfloat16 if info["dtype"] == "BF16" else mx.float32)
    mx.eval(*tensors.values())
    mx.save_safetensors(str(args.output), tensors)

    import hashlib

    digest = hashlib.sha256()
    with open(args.output, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)

    metadata = {
        "source": str(args.source),
        "source_visual_tensors": len(visual),
        "output": str(args.output),
        "output_bytes": args.output.stat().st_size,
        "copied_bytes": total,
        "sha256": digest.hexdigest(),
    }
    sidecar = args.output.with_suffix(".safetensors.json")
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(visual)} tensors, {total / 1e9:.3f} GB -> {args.output}")
    print(f"sha256 {metadata['sha256']}")
    print(f"metadata {sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
