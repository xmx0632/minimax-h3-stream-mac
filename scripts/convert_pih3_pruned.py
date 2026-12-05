#!/usr/bin/env python
"""Convert the ComfyUI pi-H3 AdaLN-pruned base + 2-step DWD adapter into the MLX streaming layout.

Inputs (read-only, never modified):

* the Comfy-Org pruned FL2VA base ``minimax_h3_fl2va_pruned_int8_convrot.safetensors``
  (int8 per-channel weights stored in a ConvRot-rotated basis plus the 1025-entry
  ``adaln_t_table``), and
* the Lakonik pi-H3 DWD adapter ``pi_h3_2step_dwd_adapter_int8_convrot.safetensors``
  (rank-64 LoRA on blocks 0..45, full replacements for blocks 46..49 / every AdaLN
  projection / the final layer, and the ``dwd_pixel_refiner`` pixel head).

Both files quantify their mainline projections as ``int8_tensorwise`` with a ConvRot
rotation: the stored weight is ``W_rot = W @ H`` per 256-channel group, where ``H`` is
the normalized *regular* Hadamard matrix (comfy_kitchen ``int8_utils._build_hadamard``).
The rotation is deterministic and parameter-free, so it inverts exactly:
``W = W_rot @ H``.

The merge mirrors ComfyUI's adapter patching (``modules/loader_utils.py`` +
``comfy/weight_adapter/lora.py``) at strength 1.0 -- the file carries no alpha keys:

* full-replacement tensors overwrite the base values;
* each LoRA contributes ``W += lora_B @ lora_A`` to the *logical* weight, i.e. after
  the ConvRot basis is undone.

Output: one safetensors in this repo's streaming checkpoint layout -- AdaLN-pruned
shell (``adaln_t_table``, 8-wide AdaLN projections from the adapter), mainline
projections re-quantized to MLX affine 4-bit group 64, everything else dense at the
dtype the runtime modules expect. The DWD head ships dense bfloat16: it runs once and
predicts pixels directly, so it never goes through 4-bit.

Tensor sizes are analytic, so the file is written in one streaming pass: the header is
laid out first and every tensor is computed, serialized and freed in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

# Self-contained on purpose: numpy + mlx only, no torch, no safetensors.
import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from h3stream.safetensor_index import SafeTensorIndex  # noqa: E402

CONVROT_GROUP = 256
QUANT_BITS = 4
QUANT_GROUP = 64

NUMPY_OF = {"F32": np.float32, "F16": np.float16, "I8": np.int8, "U8": np.uint8, "U32": np.uint32}
WIDTH_OF = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4, "I8": 1, "U8": 1}


def build_hadamard256() -> np.ndarray:
    """The normalized regular Hadamard matrix of ConvRot (comfy_kitchen _build_hadamard)."""

    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    h = h4
    size = 4
    while size < CONVROT_GROUP:
        h = np.kron(h, h4)
        size *= 4
    return h / np.float32(np.sqrt(size))


class SafeTensorReader:
    """mmap-backed reader over a safetensors header parsed by SafeTensorIndex."""

    def __init__(self, path: Path):
        self.path = path
        self.index = SafeTensorIndex(path)
        self._map = np.memmap(path, dtype=np.uint8, mode="r")

    def names(self):
        return self.index.tensors.keys()

    def has(self, name: str) -> bool:
        return name in self.index.tensors

    def numpy_of(self, name: str) -> np.ndarray:
        info = self.index.tensors[name]
        dtype = NUMPY_OF.get(info.dtype)
        if dtype is None:
            raise ValueError(f"{self.path.name}: tensor {name} has unsupported dtype {info.dtype}")
        start, end = info.absolute_offsets
        return np.asarray(self._map[start:end]).view(dtype).reshape(info.shape)

    def tensor_of(self, name: str):
        """Any supported dtype as an MLX array; bfloat16 reads through a uint16 view."""

        mx = _mx()
        info = self.index.tensors[name]
        if info.dtype == "BF16":
            raw = self.numpy_view_u16(name)
            return mx.array(raw).view(mx.bfloat16).reshape(info.shape)
        return mx.array(self.numpy_of(name))

    def numpy_view_u16(self, name: str) -> np.ndarray:
        info = self.index.tensors[name]
        start, end = info.absolute_offsets
        return np.asarray(self._map[start:end]).view(np.uint16).reshape(info.shape)

    def conf_of(self, name: str) -> dict:
        return json.loads(bytes(self.numpy_of(name).tolist()))

    def close(self) -> None:
        self._map = None


def _mx():
    import mlx.core as mx

    return mx


def to_mx(np_array):
    return _mx().array(np_array)


def serialize(value, st_dtype: str) -> bytes:
    """Serialize a numpy or MLX array as the safetensors payload for ``st_dtype``."""

    mx = _mx()
    if isinstance(value, np.ndarray):
        value = mx.array(value)
    if st_dtype == "U32":
        out = value
    elif st_dtype == "F32":
        out = value.astype(mx.float32)
    elif st_dtype == "BF16":
        out = value.astype(mx.bfloat16)
    elif st_dtype == "F16":
        out = value.astype(mx.float16)
    else:
        raise ValueError(st_dtype)
    mx.eval(out)
    if st_dtype == "BF16":
        out = out.view(mx.uint16)
    return np.array(out).tobytes()


class Plan:
    """Ordered tensor plan; each producer computes one tensor at write time."""

    def __init__(self):
        self.entries: list[tuple[str, str, tuple[int, ...], object]] = []

    def add(self, name: str, st_dtype: str, shape: tuple[int, ...], producer) -> None:
        self.entries.append((name, st_dtype, tuple(shape), producer))

    def nbytes(self, st_dtype: str, shape: tuple[int, ...]) -> int:
        count = 1
        for dim in shape:
            count *= dim
        return count * WIDTH_OF[st_dtype]

    def write(self, path: Path, metadata: dict[str, str]) -> dict[str, int]:
        header: dict[str, object] = {}
        offset = 0
        for name, st_dtype, shape, _producer in self.entries:
            span = self.nbytes(st_dtype, shape)
            header[name] = {"dtype": st_dtype, "shape": list(shape), "data_offsets": [offset, offset + span]}
            offset += span
        header["__metadata__"] = metadata
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (8 + len(header_bytes)) % 8) % 8
        header_bytes += b" " * pad

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for name, st_dtype, shape, producer in self.entries:
                data = serialize(producer(), st_dtype)
                expected = self.nbytes(st_dtype, shape)
                if len(data) != expected:
                    raise ValueError(f"{name}: wrote {len(data)} bytes, header promised {expected}")
                handle.write(data)


def dequant_convrot(reader: SafeTensorReader, name: str, hadamard_mx):
    """int8 per-channel + ConvRot basis -> logical weight, un-rotated on the GPU."""

    mx = _mx()
    conf = reader.conf_of(f"{name}.comfy_quant")
    if conf.get("format") != "int8_tensorwise" or not conf.get("convrot"):
        raise ValueError(f"{name}: unexpected comfy_quant {conf}")
    if int(conf.get("convrot_groupsize", CONVROT_GROUP)) != CONVROT_GROUP:
        raise ValueError(f"{name}: unexpected convrot groupsize {conf}")

    weight = to_mx(reader.numpy_of(f"{name}.weight")).astype(mx.float32)
    scale = to_mx(reader.numpy_of(f"{name}.weight_scale")).astype(mx.float32)
    out_features, in_features = weight.shape
    if in_features % CONVROT_GROUP:
        raise ValueError(f"{name}: in_features {in_features} not divisible by {CONVROT_GROUP}")
    w = (weight * scale).reshape(out_features, in_features // CONVROT_GROUP, CONVROT_GROUP)
    w = w @ hadamard_mx  # stored W_rot = W @ H (H symmetric, H @ H = I) => W = W_rot @ H
    return w.reshape(out_features, in_features)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="ComfyUI pruned base safetensors (int8_convrot)")
    parser.add_argument("--adapter", type=Path, required=True, help="pi-H3 DWD adapter safetensors (int8_convrot)")
    parser.add_argument("--output", type=Path, required=True, help="destination MLX streaming safetensors")
    parser.add_argument("--num-layers", type=int, default=50)
    parser.add_argument("--refiner-layers", type=int, default=2)
    parser.add_argument("--dwd-layers", type=int, default=8)
    args = parser.parse_args()

    started = time.perf_counter()
    base = SafeTensorReader(args.base)
    adapter = SafeTensorReader(args.adapter)
    hadamard = to_mx(build_hadamard256())
    plan = Plan()

    def quantized(name: str, out_features: int, in_features: int, weight_producer, bias_np=None) -> None:
        memo: dict = {}

        def compute():
            if "result" not in memo:
                mx = _mx()
                w = weight_producer().astype(mx.bfloat16)
                packed, scales, biases = mx.quantize(w, group_size=QUANT_GROUP, bits=QUANT_BITS)
                scales = scales.astype(mx.bfloat16)
                biases = biases.astype(mx.bfloat16)
                mx.eval(packed, scales, biases)
                memo["result"] = (packed, scales, biases)
            return memo["result"]

        plan.add(f"{name}.weight", "U32", (out_features, (in_features * QUANT_BITS + 31) // 32), lambda: compute()[0])
        plan.add(f"{name}.scales", "BF16", (out_features, in_features // QUANT_GROUP), lambda: compute()[1])
        plan.add(f"{name}.biases", "BF16", (out_features, in_features // QUANT_GROUP), lambda: compute()[2])
        if bias_np is not None:
            plan.add(f"{name}.bias", "BF16", tuple(bias_np.shape), lambda b=bias_np: b)

    def dense(name: str, st_dtype: str, value_np) -> None:
        """Eager dense tensor: numpy values are tiny (tables, norms, biases, heads)."""

        plan.add(name, st_dtype, tuple(np.asarray(value_np).shape), lambda v=value_np: to_mx(v))

    # ---- 1. AdaLN-pruned shell ------------------------------------------------------------
    table = base.numpy_of("adaln_t_table")
    if table.shape != (1025, 8) or table.dtype != np.float32:
        raise ValueError(f"adaln_t_table has unexpected layout {table.shape} {table.dtype}")
    dense("adaln_t_table", "F32", table)

    for name in ("video_patch_proj", "audio_patch_proj"):
        for part in ("weight", "bias"):
            dense(f"{name}.{part}", "F32", base.numpy_of(f"{name}.{part}"))

    condition_shape = tuple(base.index.tensors["condition_proj.weight"].shape)
    quantized(
        "condition_proj",
        condition_shape[0],
        condition_shape[1],
        lambda: base.tensor_of("condition_proj.weight"),
        bias_np=base.tensor_of("condition_proj.bias"),
    )

    # ---- 2. token refiner (from the base; the adapter does not touch it) -------------------
    for layer in range(args.refiner_layers):
        prefix = f"token_refiner.blocks.{layer}"
        for part in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            tensor = f"{prefix}.{part}"
            shape = tuple(base.index.tensors[f"{tensor}.weight"].shape)
            quantized(tensor, shape[0], shape[1], lambda t=tensor: base.tensor_of(f"{t}.weight"))
        for part in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            plan.add(
                f"{prefix}.{part}.weight",
                "BF16",
                tuple(base.index.tensors[f"{prefix}.{part}.weight"].shape),
                lambda t=f"{prefix}.{part}.weight": base.tensor_of(t),
            )
    plan.add(
        "token_refiner.final_norm.weight",
        "BF16",
        tuple(base.index.tensors["token_refiner.final_norm.weight"].shape),
        lambda: base.tensor_of("token_refiner.final_norm.weight"),
    )

    # ---- 3. DiT blocks: dequant + unrotate + adapter merge + requant -----------------------
    lora_blocks = sorted({int(k.split(".")[1]) for k in adapter.names() if k.startswith("blocks.") and ".lora_A." in k})
    replaced_blocks = sorted(
        {
            int(k.split(".")[1])
            for k in adapter.names()
            if k.startswith("blocks.") and k.endswith(".weight") and "lora" not in k and "adaln" not in k
        }
    )
    if lora_blocks != list(range(0, args.num_layers - 4)) or replaced_blocks != list(
        range(args.num_layers - 4, args.num_layers)
    ):
        raise ValueError(f"adapter block layout changed: lora={lora_blocks}, replaced={replaced_blocks}")

    for layer in range(args.num_layers):
        prefix = f"blocks.{layer}"
        for part in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            name = f"{prefix}.{part}.weight"
            plan.add(name, "BF16", tuple(base.index.tensors[name].shape), lambda t=name: base.tensor_of(t))

        for part in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            tensor = f"{prefix}.{part}"
            shape = base.index.tensors[f"{tensor}.weight"].shape
            if adapter.has(f"{tensor}.comfy_quant"):
                # Full replacement (this adapter replaces out_proj/fc1/fc2 of blocks 46..49).
                producer = lambda t=tensor: dequant_convrot(adapter, t, hadamard)
            elif adapter.has(f"{tensor}.lora_A.weight"):
                a_name, b_name = f"{tensor}.lora_A.weight", f"{tensor}.lora_B.weight"

                def producer(t=tensor, a=a_name, b=b_name):
                    mx = _mx()
                    weight = dequant_convrot(base, t, hadamard)
                    lora_a = to_mx(adapter.numpy_of(a)).astype(mx.float32)  # [rank, in]
                    lora_b = to_mx(adapter.numpy_of(b)).astype(mx.float32)  # [out, rank]
                    return weight + lora_b @ lora_a
            else:
                # qkv_proj carries neither a LoRA nor a replacement; the base stands alone.
                producer = lambda t=tensor: dequant_convrot(base, t, hadamard)

            quantized(tensor, shape[0], shape[1], producer)
        print(f"planned {prefix}", flush=True)

        # AdaLN weights come from the adapter (pi-Flow retrained all 50); the adapter only
        # ships biases for the fully-replaced blocks, the rest keep the base's bias.
        weight = adapter.numpy_of(f"{prefix}.adaln_proj.linear.weight")
        dense(f"{prefix}.adaln_proj.linear.weight", "F32", weight)
        bias_name = f"{prefix}.adaln_proj.linear.bias"
        bias_source = adapter if adapter.has(bias_name) else base
        dense(f"{prefix}.adaln_proj.linear.bias", "F32", bias_source.numpy_of(bias_name))

    # ---- 4. final layer (the adapter replaces every tensor) --------------------------------
    for part in ("weight", "bias"):
        dense(f"final_layer.adaln_proj.linear.{part}", "F32", adapter.numpy_of(f"final_layer.adaln_proj.linear.{part}"))
    for head in ("video_out", "audio_out"):
        for part in ("weight", "bias"):
            dense(f"final_layer.{head}.{part}", "F32", adapter.numpy_of(f"final_layer.{head}.{part}"))
    plan.add(
        "final_layer.norm.weight",
        "BF16",
        tuple(adapter.index.tensors["final_layer.norm.weight"].shape),
        lambda: adapter.tensor_of("final_layer.norm.weight"),
    )

    # ---- 5. DWD head (dense bfloat16: it predicts pixels directly) -------------------------
    for part in ("weight", "bias"):
        dense(f"dwd_norm_out.linear.{part}", "F32", adapter.numpy_of(f"dwd_norm_out.linear.{part}"))

    refiner = "dwd_pixel_refiner"
    for part in ("feature_expand", "first_frame_proj_out", "proj_out", "norm_out"):
        for half in ("weight", "bias"):
            name = f"{refiner}.{part}.{half}"
            plan.add(name, "BF16", tuple(adapter.index.tensors[name].shape), lambda t=name: adapter.tensor_of(t))
    plan.add(
        f"{refiner}.register_tokens",
        "BF16",
        tuple(adapter.index.tensors[f"{refiner}.register_tokens"].shape),
        lambda: adapter.tensor_of(f"{refiner}.register_tokens"),
    )

    for layer in range(args.dwd_layers):
        prefix = f"{refiner}.blocks.{layer}"
        for part in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
            tensor = f"{prefix}.{part}"
            shape = tuple(adapter.index.tensors[f"{tensor}.weight"].shape)
            plan.add(f"{tensor}.weight", "BF16", shape, lambda t=tensor: dequant_convrot(adapter, t, hadamard))
            bias = adapter.numpy_of(f"{tensor}.bias")
            plan.add(f"{tensor}.bias", "BF16", tuple(bias.shape), lambda b=bias: to_mx(b))
        for part in ("norm1", "norm2"):
            name = f"{prefix}.{part}.weight"
            plan.add(name, "BF16", tuple(adapter.index.tensors[name].shape), lambda t=name: adapter.tensor_of(t))
        for part in ("scale1", "scale2"):  # bare keys in the adapter, no ".weight" suffix
            name = f"{prefix}.{part}"
            plan.add(name, "BF16", tuple(adapter.index.tensors[name].shape), lambda t=name: adapter.tensor_of(t))
        print(f"planned {prefix}", flush=True)

    metadata = {
        "license": "MiniMax H3 Community License Agreement",
        "base": f"{args.base.name} (Comfy-Org MiniMax-H3 pruned FL2VA, int8_convrot)",
        "adapter": f"{args.adapter.name} (Lakonik pi-H3 2-step DWD, int8_convrot)",
        "quantization": f"mainline affine {QUANT_BITS}-bit g{QUANT_GROUP}; dwd head dense bf16",
        "modification": "dequantized int8_tensorwise, ConvRot Hadamard-256 inverted, adapter merged at strength 1.0",
    }
    plan.write(args.output, metadata)
    base.close()
    adapter.close()

    digest = hashlib.sha256()
    with open(args.output, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    print(f"written: {args.output} ({args.output.stat().st_size / 1e9:.2f} GB)")
    print(f"sha256: {digest.hexdigest()}")
    print(f"elapsed: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
