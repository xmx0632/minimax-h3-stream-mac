"""Small, dependency-free safetensors index and range reader.

The streaming runner must be able to inspect a checkpoint without asking
``safetensors`` (or PyTorch) to materialize its tensors.  Safetensors stores an
unsigned little-endian header length, a JSON header, and then one contiguous
data region.  Tensor offsets in the JSON are relative to that data region.

This module deliberately returns raw bytes.  Interpreting those bytes as a
specific tensor dtype belongs to the quantization/weight-loading layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Any, Iterator, Mapping


_LENGTH_PREFIX_BYTES = 8
_DEFAULT_MAX_HEADER_BYTES = 100_000_000

# Safetensors currently represents BOOL as one byte.  The FP4 checkpoint used
# by H3 stores packed values as U8, so there is intentionally no guessed FP4
# dtype here.
_DTYPE_BITS: Mapping[str, int] = MappingProxyType(
    {
        "BOOL": 8,
        "I8": 8,
        "U8": 8,
        "I16": 16,
        "U16": 16,
        "I32": 32,
        "U32": 32,
        "I64": 64,
        "U64": 64,
        "F8_E4M3": 8,
        "F8_E4M3FN": 8,
        "F8_E5M2": 8,
        "F8_E8M0": 8,
        "F16": 16,
        "BF16": 16,
        "F32": 32,
        "F64": 64,
    }
)


class SafeTensorFormatError(ValueError):
    """Raised when a file is not a structurally valid safetensors file."""


@dataclass(frozen=True, slots=True)
class TensorInfo:
    """Metadata and byte locations for one tensor."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    absolute_offsets: tuple[int, int]

    @property
    def numel(self) -> int:
        """Number of logical elements described by ``shape``."""

        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Number of stored bytes occupied by the tensor."""

        return self.data_offsets[1] - self.data_offsets[0]

    @property
    def absolute_start(self) -> int:
        return self.absolute_offsets[0]

    @property
    def absolute_end(self) -> int:
        return self.absolute_offsets[1]


# A descriptive alias for callers that prefer "record" terminology.
TensorRecord = TensorInfo


def _json_object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SafeTensorFormatError(f"duplicate JSON key in safetensors header: {key!r}")
        result[key] = value
    return result


def _is_plain_int(value: object) -> bool:
    # bool is an int subclass, but it is never a valid shape or offset.
    return isinstance(value, int) and not isinstance(value, bool)


def _expected_nbytes(dtype: str, shape: tuple[int, ...]) -> int:
    try:
        bits = _DTYPE_BITS[dtype]
    except KeyError as exc:
        raise SafeTensorFormatError(f"unsupported safetensors dtype: {dtype!r}") from exc
    return (math.prod(shape) * bits + 7) // 8


class SafeTensorIndex:
    """Parse and validate a safetensors header without loading tensor data."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_header_bytes: int = _DEFAULT_MAX_HEADER_BYTES,
    ) -> None:
        if not _is_plain_int(max_header_bytes) or max_header_bytes <= 0:
            raise ValueError("max_header_bytes must be a positive integer")

        self.path = Path(path)
        try:
            file_size = self.path.stat().st_size
        except OSError as exc:
            raise SafeTensorFormatError(f"cannot stat safetensors file {self.path}: {exc}") from exc

        if file_size < _LENGTH_PREFIX_BYTES:
            raise SafeTensorFormatError("file is shorter than the 8-byte header prefix")

        try:
            with self.path.open("rb") as handle:
                prefix = handle.read(_LENGTH_PREFIX_BYTES)
                header_size = struct.unpack("<Q", prefix)[0]
                if header_size == 0:
                    raise SafeTensorFormatError("safetensors header length is zero")
                if header_size > max_header_bytes:
                    raise SafeTensorFormatError(
                        f"safetensors header is {header_size} bytes; limit is {max_header_bytes}"
                    )
                if header_size > file_size - _LENGTH_PREFIX_BYTES:
                    raise SafeTensorFormatError("declared safetensors header extends past end of file")
                header_bytes = handle.read(header_size)
        except SafeTensorFormatError:
            raise
        except (OSError, struct.error) as exc:
            raise SafeTensorFormatError(f"cannot read safetensors header: {exc}") from exc

        if len(header_bytes) != header_size:
            raise SafeTensorFormatError("truncated safetensors header")
        if not header_bytes.startswith(b"{"):
            raise SafeTensorFormatError("safetensors JSON header must begin with '{'")

        try:
            header_text = header_bytes.decode("utf-8")
            parsed = json.loads(header_text, object_pairs_hook=_json_object_without_duplicate_keys)
        except SafeTensorFormatError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SafeTensorFormatError(f"invalid safetensors JSON header: {exc}") from exc

        if not isinstance(parsed, dict):
            raise SafeTensorFormatError("safetensors JSON root must be an object")

        data_start = _LENGTH_PREFIX_BYTES + header_size
        data_size = file_size - data_start
        metadata = parsed.pop("__metadata__", {})
        # MLX 0.32 writes ``"__metadata__": null`` when no metadata was
        # supplied. Treat that canonical MLX output as an empty mapping.
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in metadata.items()
        ):
            raise SafeTensorFormatError("__metadata__ must be an object of string keys and values")

        tensors: dict[str, TensorInfo] = {}
        for name, raw_info in parsed.items():
            tensors[name] = self._parse_tensor_info(name, raw_info, data_start, data_size)

        self._validate_contiguous_data_region(tuple(tensors.values()), data_size)

        self.file_size = file_size
        self.header_size = header_size
        self.data_start = data_start
        self.data_size = data_size
        self.metadata: Mapping[str, str] = MappingProxyType(dict(metadata))
        self.tensors: Mapping[str, TensorInfo] = MappingProxyType(tensors)

    @staticmethod
    def _parse_tensor_info(
        name: object,
        raw_info: object,
        data_start: int,
        data_size: int,
    ) -> TensorInfo:
        if not isinstance(name, str) or not name:
            raise SafeTensorFormatError("tensor names must be non-empty strings")
        if not isinstance(raw_info, dict):
            raise SafeTensorFormatError(f"tensor {name!r} metadata must be an object")
        if set(raw_info) != {"dtype", "shape", "data_offsets"}:
            raise SafeTensorFormatError(
                f"tensor {name!r} metadata must contain exactly dtype, shape, and data_offsets"
            )

        dtype = raw_info["dtype"]
        shape_raw = raw_info["shape"]
        offsets_raw = raw_info["data_offsets"]
        if not isinstance(dtype, str):
            raise SafeTensorFormatError(f"tensor {name!r} dtype must be a string")
        if not isinstance(shape_raw, list) or any(
            not _is_plain_int(dim) or dim < 0 for dim in shape_raw
        ):
            raise SafeTensorFormatError(
                f"tensor {name!r} shape must be a list of non-negative integers"
            )
        if (
            not isinstance(offsets_raw, list)
            or len(offsets_raw) != 2
            or any(not _is_plain_int(offset) for offset in offsets_raw)
        ):
            raise SafeTensorFormatError(
                f"tensor {name!r} data_offsets must be a two-integer list"
            )

        shape = tuple(shape_raw)
        start, end = offsets_raw
        if start < 0 or end < start:
            raise SafeTensorFormatError(f"tensor {name!r} has invalid data_offsets {offsets_raw}")
        if end > data_size:
            raise SafeTensorFormatError(f"tensor {name!r} extends past the data region")

        expected = _expected_nbytes(dtype, shape)
        actual = end - start
        if actual != expected:
            raise SafeTensorFormatError(
                f"tensor {name!r} stores {actual} bytes but {dtype}{shape} requires {expected}"
            )

        return TensorInfo(
            name=name,
            dtype=dtype,
            shape=shape,
            data_offsets=(start, end),
            absolute_offsets=(data_start + start, data_start + end),
        )

    @staticmethod
    def _validate_contiguous_data_region(
        tensors: tuple[TensorInfo, ...], data_size: int
    ) -> None:
        cursor = 0
        for info in sorted(tensors, key=lambda item: item.data_offsets):
            start, end = info.data_offsets
            if start != cursor:
                problem = "overlap" if start < cursor else "gap"
                raise SafeTensorFormatError(
                    f"tensor data contains a {problem} before {info.name!r}: "
                    f"expected offset {cursor}, got {start}"
                )
            cursor = end
        if cursor != data_size:
            raise SafeTensorFormatError(
                f"tensor data covers {cursor} bytes but file data region has {data_size} bytes"
            )

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        max_header_bytes: int = _DEFAULT_MAX_HEADER_BYTES,
    ) -> "SafeTensorIndex":
        return cls(path, max_header_bytes=max_header_bytes)

    def __len__(self) -> int:
        return len(self.tensors)

    def __iter__(self) -> Iterator[str]:
        return iter(self.tensors)

    def __contains__(self, name: object) -> bool:
        return name in self.tensors

    def __getitem__(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"tensor not found in {self.path}: {name}") from exc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.tensors)

    def tensor(self, name: str) -> TensorInfo:
        """Return metadata for ``name``."""

        return self[name]

    def read_range(
        self,
        name: str,
        *,
        offset: int = 0,
        length: int | None = None,
    ) -> bytes:
        """Read a byte range relative to one tensor, without reading neighbors."""

        info = self[name]
        if not _is_plain_int(offset) or offset < 0 or offset > info.nbytes:
            raise ValueError(f"offset must be between 0 and {info.nbytes}")
        if length is None:
            length = info.nbytes - offset
        if not _is_plain_int(length) or length < 0 or offset + length > info.nbytes:
            raise ValueError("requested range extends outside the tensor")
        if length == 0:
            return b""

        fd = os.open(self.path, os.O_RDONLY)
        try:
            return self._pread_exact(fd, info.absolute_start + offset, length)
        finally:
            os.close(fd)

    @staticmethod
    def _pread_exact(fd: int, absolute_offset: int, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        cursor = absolute_offset
        while remaining:
            chunk = os.pread(fd, remaining, cursor)
            if not chunk:
                raise SafeTensorFormatError("unexpected EOF while reading tensor bytes")
            chunks.append(chunk)
            cursor += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def read_tensor_bytes(self, name: str) -> bytes:
        """Read all bytes for one tensor.

        For large weights, prefer :meth:`iter_tensor_chunks` to avoid allocating
        the complete stored tensor in Python at once.
        """

        return self.read_range(name)

    # Short alias useful in weight-loader code.
    read_raw = read_tensor_bytes

    def iter_tensor_chunks(self, name: str, *, chunk_size: int = 8 * 1024 * 1024) -> Iterator[bytes]:
        """Yield one tensor's raw bytes in bounded chunks."""

        if not _is_plain_int(chunk_size) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        info = self[name]
        fd = os.open(self.path, os.O_RDONLY)
        try:
            cursor = info.absolute_start
            remaining = info.nbytes
            while remaining:
                requested = min(chunk_size, remaining)
                chunk = self._pread_exact(fd, cursor, requested)
                yield chunk
                cursor += len(chunk)
                remaining -= len(chunk)
        finally:
            os.close(fd)


__all__ = [
    "SafeTensorFormatError",
    "SafeTensorIndex",
    "TensorInfo",
    "TensorRecord",
]
