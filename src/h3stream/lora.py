"""Runtime low-rank (LoRA) side branch for the streamed 4-bit DiT.

The Turbo distillation adapter ships one ``lora_A``/``lora_B`` matrix pair per
target module with the convention ``W_eff = W + lora_B @ lora_A`` and alpha
equal to rank, so there is no extra scaling. The base 4-bit weights are left
untouched: each wrapped projection computes its quantized output as usual and
adds the bf16 low-rank branch on the side. Folding the delta back into the
weights instead would round it through the same 4-bit grid and soften the
adapter, so the side branch is also the sharper application mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterator, Mapping

import mlx.core as mx
import mlx.nn as nn


A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"

# A wrappable projection: plain ``nn.Linear`` or ``nn.QuantizedLinear`` (which is
# its own Module type in this MLX release, not an ``nn.Linear`` subclass).
LinearLike = Any

_CORE_TARGET = re.compile(r"^blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))$")
_BLOCK_ADALN_TARGET = re.compile(r"^blocks\.(\d+)\.adaln_proj\.linear$")
_FINAL_ADALN_TARGET = re.compile(r"^final_layer\.adaln_proj\.linear$")
_REFINER_TARGET = re.compile(
    r"^token_refiner\.blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))$"
)


class LoraError(RuntimeError):
    pass


def _linear_dims(layer: "LinearLike") -> tuple[int, int]:
    """Input/output features of a plain or quantized Linear.

    ``QuantizedLinear`` in this MLX release keeps no dimension attributes: the
    dense layer exposes ``in_features``/``out_features``, while the quantized
    one has to be measured through its per-group ``scales`` shape.
    """

    in_features = getattr(layer, "in_features", None)
    if in_features is not None:
        return int(in_features), int(layer.out_features)
    scales = getattr(layer, "scales", None)
    if scales is not None:
        group = int(getattr(layer, "group_size", 64))
        return int(scales.shape[1]) * group, int(scales.shape[0])
    return int(layer.weight.shape[1]), int(layer.weight.shape[0])


@dataclass(frozen=True, slots=True)
class LoraPair:
    """One module's adapter: ``out += scale * (x @ A^T) @ B^T``."""

    a: mx.array  # (rank, in_features)
    b: mx.array  # (out_features, rank)
    scale: float


class LoRALinear(nn.Module):
    """A (possibly quantized) Linear plus its low-rank side branch.

    The base stays a child module, so packed weights, scales and biases keep
    flowing from the checkpoint untouched.
    """

    def __init__(self, base: "LinearLike", pair: LoraPair):
        super().__init__()
        self.base = base
        self.lora_a = pair.a
        self.lora_b = pair.b
        self.scale = pair.scale

    @property
    def scales(self):
        # ``param_dtype`` reads ``scales`` to find a quantized layer's compute
        # dtype; delegate so wrapped projections keep reporting the base's.
        return self.base.scales

    @property
    def in_features(self) -> int:
        return _linear_dims(self.base)[0]

    @property
    def out_features(self) -> int:
        return _linear_dims(self.base)[1]

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        delta = (x.astype(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T
        if self.scale != 1.0:
            delta = delta * self.scale
        return out + delta.astype(out.dtype)


def load_lora_adapters(path: str | Path, *, strength: float = 1.0) -> dict[str, LoraPair]:
    """Load one safetensors LoRA file into resident bf16 side-branch pairs.

    The file's documented convention is ``W_eff = W + lora_B @ lora_A`` with
    alpha = rank (scale 1.0); ``strength`` is the only multiplier applied.
    """

    if not isinstance(strength, (int, float)) or not 0.0 < float(strength) <= 2.0:
        raise LoraError(f"lora strength must be in (0, 2], got {strength!r}")
    source = Path(path)
    if not source.is_file():
        raise LoraError(f"LoRA file not found: {source}")

    raw = dict(mx.load(str(source)))
    a_map = {key[: -len(A_SUFFIX)]: value for key, value in raw.items() if key.endswith(A_SUFFIX)}
    b_map = {key[: -len(B_SUFFIX)]: value for key, value in raw.items() if key.endswith(B_SUFFIX)}
    if not a_map:
        raise LoraError(f"no '*{A_SUFFIX}' tensors in {source.name}")
    only_a = sorted(set(a_map) - set(b_map))
    only_b = sorted(set(b_map) - set(a_map))
    if only_a or only_b:
        raise LoraError(
            f"unpaired LoRA matrices: A-only {only_a[:3]}, B-only {only_b[:3]}"
        )
    unexpected = sorted(
        key for key in raw if not (key.endswith(A_SUFFIX) or key.endswith(B_SUFFIX))
    )
    if unexpected:
        raise LoraError(f"unexpected non-LoRA tensors: {unexpected[:5]}")

    pairs: dict[str, LoraPair] = {}
    for module in sorted(a_map):
        a, b = a_map[module], b_map[module]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise LoraError(
                f"rank mismatch for {module}: A {tuple(a.shape)} vs B {tuple(b.shape)}"
            )
        pairs[module] = LoraPair(a=a, b=b, scale=float(strength))
    mx.eval(*[pair.a for pair in pairs.values()], *[pair.b for pair in pairs.values()])
    return pairs


def verify_lora_targets(store_names: Any, adapters: Mapping[str, LoraPair]) -> None:
    """Check that every adapter module has same-named base tensors in the DiT."""

    names = set(store_names)
    missing: list[str] = []
    for module in adapters:
        quantized = all(f"{module}.{suffix}" in names for suffix in ("weight", "scales", "biases"))
        dense = not quantized and f"{module}.weight" in names
        if not (quantized or dense):
            missing.append(module)
    if missing:
        raise LoraError(
            f"{len(missing)}/{len(adapters)} LoRA targets have no matching base tensors, "
            f"e.g. {missing[:4]}"
        )


def audit_lora_adapters(
    adapters: Mapping[str, LoraPair], config: Any
) -> dict[str, int]:
    """Validate the module multiset against the DiT geometry; return a summary.

    Expected: per transformer block 4 core projections plus its AdaLN, one
    final-layer AdaLN, and 4 core projections per token-refiner block.
    """

    layers = int(getattr(config, "num_layers", 50))
    refiner_layers = int(getattr(config, "token_refiner_num_layers", 2))

    core = sum(1 for key in adapters if _CORE_TARGET.match(key))
    block_adaln = sum(1 for key in adapters if _BLOCK_ADALN_TARGET.match(key))
    final_adaln = sum(1 for key in adapters if _FINAL_ADALN_TARGET.match(key))
    refiner = sum(1 for key in adapters if _REFINER_TARGET.match(key))
    problems: list[str] = []
    if core != 4 * layers:
        problems.append(f"core projections {core} != 4*{layers}")
    if block_adaln != layers:
        problems.append(f"block AdaLN {block_adaln} != {layers}")
    if final_adaln != 1:
        problems.append(f"final-layer AdaLN {final_adaln} != 1")
    if refiner != 4 * refiner_layers:
        problems.append(f"token-refiner projections {refiner} != 4*{refiner_layers}")
    counted = core + block_adaln + final_adaln + refiner
    if counted != len(adapters):
        problems.append(f"{len(adapters) - counted} adapters match no known target pattern")
    for layer in range(layers):
        per_layer = sum(
            1
            for key in adapters
            if _CORE_TARGET.match(key) and int(_CORE_TARGET.match(key).group(1)) == layer
        ) + sum(
            1
            for key in adapters
            if _BLOCK_ADALN_TARGET.match(key)
            and int(_BLOCK_ADALN_TARGET.match(key).group(1)) == layer
        )
        if per_layer != 5:
            problems.append(f"block {layer} has {per_layer} adapters, expected 5")
            break
    if problems:
        raise LoraError("LoRA adapter audit failed: " + "; ".join(problems))
    return {
        "blocks_core": core,
        "blocks_adaln": block_adaln,
        "final_adaln": final_adaln,
        "token_refiner": refiner,
        "total": len(adapters),
    }


def _iter_linear_slots(module: nn.Module, prefix: str = "") -> Iterator[tuple[str, nn.Module, str, "LinearLike"]]:
    """Yield ``(dotted_path, parent, attr_name, linear)`` for every Linear below ``module``.

    ``nn.Module`` is dict-like: ``items()`` yields its module-valued children
    (lists of submodules included), which is exactly the descent this walk needs.
    """

    for name, child in module.items():
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(child, (nn.Linear, nn.QuantizedLinear, LoRALinear)):
            yield path, module, name, child  # a wrapper is also a leaf: never re-descend
        elif isinstance(child, nn.Module):
            yield from _iter_linear_slots(child, path)
        elif isinstance(child, (list, tuple)):
            for index, item in enumerate(child):
                if isinstance(item, nn.Module):
                    yield from _iter_linear_slots(item, f"{path}.{index}")


def _check_pair(linear: "LinearLike", pair: LoraPair, path: str) -> None:
    in_features, out_features = _linear_dims(linear)
    if in_features != pair.a.shape[1] or out_features != pair.b.shape[0]:
        raise LoraError(
            f"shape mismatch at {path}: base ({in_features} -> {out_features}) "
            f"vs adapter (A {tuple(pair.a.shape)}, B {tuple(pair.b.shape)})"
        )


def attach_lora(root: nn.Module, adapters: Mapping[str, LoraPair], *, prefix: str = "") -> int:
    """Replace adapter-targeted Linears under ``root`` with LoRA-wrapped versions.

    ``prefix`` is ``root``'s dotted path in the full model (for example
    ``"blocks.7."``) so adapter keys — which use full model paths — resolve
    against modules loaded with their block prefix stripped. Returns how many
    projections were wrapped.
    """

    if not adapters:
        return 0
    if prefix and not prefix.endswith("."):
        raise LoraError(f"prefix must be empty or end with '.', got {prefix!r}")
    wrapped = 0
    for path, parent, name, linear in _iter_linear_slots(root):
        if isinstance(linear, LoRALinear):
            continue  # already wrapped; a second attach must not double-apply
        pair = adapters.get(prefix + path)
        if pair is None:
            continue
        _check_pair(linear, pair, prefix + path)
        setattr(parent, name, LoRALinear(linear, pair))
        wrapped += 1
    return wrapped


__all__ = [
    "LoraError",
    "LoraPair",
    "LoRALinear",
    "attach_lora",
    "audit_lora_adapters",
    "load_lora_adapters",
    "verify_lora_targets",
]
