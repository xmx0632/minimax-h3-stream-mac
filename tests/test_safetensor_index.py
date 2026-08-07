from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest

from h3stream.safetensor_index import SafeTensorFormatError, SafeTensorIndex


def _write_synthetic_safetensors(
    path: Path,
    tensors: list[tuple[str, str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = bytearray()
    for name, dtype, shape, payload in tensors:
        start = len(data)
        data.extend(payload)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(data)],
        }

    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def test_indexes_metadata_and_reads_only_requested_tensor_range(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    _write_synthetic_safetensors(
        path,
        [
            ("first", "U8", [4], b"abcd"),
            ("second", "F16", [2], b"WXYZ"),
        ],
        metadata={"format": "test"},
    )

    index = SafeTensorIndex(path)

    assert len(index) == 2
    assert index.names == ("first", "second")
    assert index.metadata == {"format": "test"}
    assert index["second"].dtype == "F16"
    assert index["second"].shape == (2,)
    assert index["second"].numel == 2
    assert index["second"].nbytes == 4
    assert index.read_range("first", offset=1, length=2) == b"bc"
    assert index.read_tensor_bytes("second") == b"WXYZ"
    assert b"".join(index.iter_tensor_chunks("first", chunk_size=3)) == b"abcd"


def test_scalar_shape_has_one_element(tmp_path: Path) -> None:
    path = tmp_path / "scalar.safetensors"
    _write_synthetic_safetensors(path, [("scale", "F32", [], b"1234")])
    info = SafeTensorIndex.from_file(path).tensor("scale")
    assert info.numel == 1
    assert info.nbytes == 4


def test_rejects_tensor_byte_count_that_disagrees_with_dtype_and_shape(tmp_path: Path) -> None:
    path = tmp_path / "bad-size.safetensors"
    _write_synthetic_safetensors(path, [("bad", "F32", [2], b"1234")])
    with pytest.raises(SafeTensorFormatError, match="requires 8"):
        SafeTensorIndex(path)


def test_rejects_gap_in_data_offsets(tmp_path: Path) -> None:
    path = tmp_path / "gap.safetensors"
    header = {
        "a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        "b": {"dtype": "U8", "shape": [1], "data_offsets": [2, 3]},
    }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"abc")

    with pytest.raises(SafeTensorFormatError, match="gap"):
        SafeTensorIndex(path)


def test_rejects_header_declared_past_eof(tmp_path: Path) -> None:
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(struct.pack("<Q", 128) + b"{}")
    with pytest.raises(SafeTensorFormatError, match="extends past"):
        SafeTensorIndex(path)


def test_range_read_does_not_escape_tensor(tmp_path: Path) -> None:
    path = tmp_path / "bounds.safetensors"
    _write_synthetic_safetensors(path, [("x", "U8", [3], b"abc")])
    index = SafeTensorIndex(path)
    with pytest.raises(ValueError, match="outside"):
        index.read_range("x", offset=2, length=2)


def test_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.safetensors"
    encoded = (
        b'{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
        b'"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    )
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"a")
    with pytest.raises(SafeTensorFormatError, match="duplicate"):
        SafeTensorIndex(path)
