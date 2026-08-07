"""Build a tiny virtual layer index over monolithic H3 safetensors files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Iterable

from .safetensor_index import SafeTensorIndex, TensorInfo


_DIT_BLOCK = re.compile(r"^blocks\.(\d+)\.")
_TEXT_LAYER = re.compile(r"^(?:model\.)?layers\.(\d+)\.")


@dataclass(frozen=True, slots=True)
class VirtualGroup:
    name: str
    tensors: tuple[str, ...]
    stored_bytes: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _group(index: SafeTensorIndex, names: Iterable[str], group_name: str) -> VirtualGroup:
    ordered = tuple(sorted(names, key=lambda name: index[name].absolute_start))
    return VirtualGroup(group_name, ordered, sum(index[name].nbytes for name in ordered))


def group_dit(index: SafeTensorIndex) -> tuple[VirtualGroup, ...]:
    buckets: dict[str, list[str]] = {"dit.static": []}
    for name in index:
        match = _DIT_BLOCK.match(name)
        if match:
            layer = int(match.group(1))
            kind = "adaln" if ".adaln_proj." in name else "core"
            buckets.setdefault(f"dit.{kind}.{layer:02d}", []).append(name)
        elif name.startswith("token_refiner."):
            refiner_match = re.match(r"^token_refiner\.blocks\.(\d+)\.", name)
            suffix = f".{int(refiner_match.group(1)):02d}" if refiner_match else ".static"
            buckets.setdefault("dit.refiner" + suffix, []).append(name)
        else:
            buckets["dit.static"].append(name)
    return tuple(_group(index, names, key) for key, names in sorted(buckets.items()) if names)


def group_text_encoder(index: SafeTensorIndex, *, max_layers: int = 50) -> tuple[VirtualGroup, ...]:
    buckets: dict[str, list[str]] = {"text.static": []}
    for name in index:
        normalized = name.removeprefix("model.language_model.")
        match = _TEXT_LAYER.match(normalized)
        if match:
            layer = int(match.group(1))
            if layer < max_layers:
                buckets.setdefault(f"text.layer.{layer:02d}", []).append(name)
            continue
        if "visual" in normalized or name.startswith("lm_head") or normalized.startswith("norm."):
            continue
        buckets["text.static"].append(name)
    return tuple(_group(index, names, key) for key, names in sorted(buckets.items()) if names)


def build_virtual_layout(
    transformer_path: str | Path,
    text_encoder_path: str | Path,
) -> dict[str, object]:
    dit = SafeTensorIndex(transformer_path)
    text = SafeTensorIndex(text_encoder_path)
    return {
        "format": "h3-stream-virtual-layout-v1",
        "sources": {
            "transformer": {"path": str(Path(transformer_path)), "size": dit.file_size, "header_size": dit.header_size},
            "text_encoder": {"path": str(Path(text_encoder_path)), "size": text.file_size, "header_size": text.header_size},
        },
        "groups": [group.as_dict() for group in (*group_text_encoder(text), *group_dit(dit))],
    }


def save_virtual_layout(path: str | Path, layout: dict[str, object]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination

