"""Capture an ONNX model and its external tensor data once, for ONNX Runtime to consume.

`capture_onnx(path)` reads the model file once and parses it with the official `onnx`
protobuf classes. Every `TensorProto` the model can carry is visited structurally: graph
initializers, sparse initializers (values and indices), tensors in node attributes (single,
lists, and sparse), nested graphs in attributes (`If`, `Loop`, `Scan` bodies and graph
lists), model-local functions and their default attributes, and training-info graphs.

A tensor stored outside the model (`data_location: EXTERNAL`) must declare a relative
`location` inside the model's folder, optional decimal `offset` and `length`, and an
optional SHA-1 `checksum` of the referenced file. Each declaration is validated: missing
or duplicate keys, unknown keys, absolute or escaping paths, missing or non-regular files,
ranges outside the file, inline data beside an external reference, element types that
cannot be stored externally, and a byte count that differs from the tensor's shape are
rejected. Each referenced file is read once; its bytes are embedded into an owned copy of
the model as `raw_data`, and the serialized copy is what ONNX Runtime receives.

Nothing is staged on disk, so nothing has to be cleaned up, and later changes to the model
file or its weight files cannot change what runs. The identity records the original model
bytes, each external file and tensor range, and the hash of the exact bytes handed to the
runtime.

The `onnx` package is imported only when a model is captured; install it with
`interactionbench[onnx]`. Plugins that run ONNX policies declare that extra.
"""

import hashlib
import importlib
import math
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .api import InteractionBenchError

CAPTURE_SCHEMA = "interactionbench.onnx-capture.v1"
# Protocol buffers cannot serialize or parse a message of 2 GiB or more.
PROTOBUF_LIMIT = 2**31 - 1
_EXTERNAL_KEYS = frozenset({"location", "offset", "length", "checksum"})
_DECIMAL = re.compile(r"[0-9]+")
_SHA1 = re.compile(r"[0-9a-fA-F]{40}")
# Bits per element of every fixed-width TensorProto data type, by enum name. Names that the
# installed onnx does not define are skipped. STRING and UNDEFINED have no fixed width.
_ELEMENT_BITS = {
    "FLOAT": 32,
    "UINT8": 8,
    "INT8": 8,
    "UINT16": 16,
    "INT16": 16,
    "INT32": 32,
    "INT64": 64,
    "BOOL": 8,
    "FLOAT16": 16,
    "DOUBLE": 64,
    "UINT32": 32,
    "UINT64": 64,
    "COMPLEX64": 64,
    "COMPLEX128": 128,
    "BFLOAT16": 16,
    "FLOAT8E4M3FN": 8,
    "FLOAT8E4M3FNUZ": 8,
    "FLOAT8E5M2": 8,
    "FLOAT8E5M2FNUZ": 8,
    "FLOAT8E8M0": 8,
    "UINT4": 4,
    "INT4": 4,
    "FLOAT4E2M1": 4,
    "UINT2": 2,
    "INT2": 2,
}
_INLINE_FIELDS = (
    "float_data",
    "int32_data",
    "string_data",
    "int64_data",
    "double_data",
    "uint64_data",
)


@dataclass(frozen=True)
class CapturedOnnx:
    """A detached ONNX model: the bytes ONNX Runtime must load, and their identity.

    `model_bytes` is either the model file exactly as read (no external data) or a
    serialized copy with every external tensor embedded from the captured bytes.
    """

    model_bytes: bytes
    identity: dict[str, Any]


def _onnx() -> Any:
    try:
        return importlib.import_module("onnx")
    except ImportError as error:
        raise InteractionBenchError(
            "Loading ONNX models needs the onnx package; install interactionbench[onnx]"
        ) from error


class _CapturedFiles:
    """Bytes of the model and each referenced file, read once and reused by later references."""

    def __init__(self, folder: Path, model: Path, data: bytes) -> None:
        self.folder = folder
        self.files: dict[Path, bytes] = {model.resolve(): data}
        self.names: dict[Path, str] = {model.resolve(): model.name}

    def read(self, location: str, label: str) -> tuple[Path, bytes]:
        target = self.folder / location
        try:
            resolved = target.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise InteractionBenchError(
                f"{label}: external data file {location!r} is missing: {error}"
            ) from error
        if not resolved.is_relative_to(self.folder):
            raise InteractionBenchError(
                f"{label}: external data {location!r} resolves outside the model's folder"
            )
        if resolved not in self.files:
            try:
                with open(resolved, "rb") as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise InteractionBenchError(
                            f"{label}: external data {location!r} is not a regular file"
                        )
                    self.files[resolved] = stream.read()
            except OSError as error:
                raise InteractionBenchError(
                    f"{label}: cannot read external data {location!r}: {error}"
                ) from error
            self.names[resolved] = location
        return resolved, self.files[resolved]


def _location(value: str, label: str) -> str:
    if not value:
        raise InteractionBenchError(f"{label}: external data location is empty")
    if (
        "\0" in value
        or "\\" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or PureWindowsPath(value).drive
    ):
        raise InteractionBenchError(
            f"{label}: external data location {value!r} must be a relative POSIX path"
        )
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise InteractionBenchError(
            f"{label}: external data location {value!r} must not contain empty, '.' or '..' "
            "components"
        )
    return value


def _decimal(value: str, key: str, label: str) -> int:
    if _DECIMAL.fullmatch(value) is None:
        raise InteractionBenchError(
            f"{label}: external data {key} {value!r} must be a nonnegative decimal integer"
        )
    return int(value)


def _expected_bytes(onnx: Any, tensor: Any, label: str) -> int:
    widths = {
        getattr(onnx.TensorProto, name): bits
        for name, bits in _ELEMENT_BITS.items()
        if hasattr(onnx.TensorProto, name)
    }
    if tensor.data_type == onnx.TensorProto.STRING:
        raise InteractionBenchError(f"{label}: string tensors cannot use external data")
    if tensor.HasField("segment"):
        raise InteractionBenchError(
            f"{label}: segmented external tensors are not supported by the runtime profile"
        )
    bits = widths.get(tensor.data_type)
    if bits is None:
        raise InteractionBenchError(
            f"{label}: external data for element type {tensor.data_type} is not supported"
        )
    if any(dim < 0 for dim in tensor.dims):
        raise InteractionBenchError(f"{label}: tensor dimensions must be nonnegative")
    count = math.prod(int(dim) for dim in tensor.dims)
    return (count * bits + 7) // 8


def _tensors(onnx: Any, model: Any) -> Iterator[tuple[str, Any]]:
    """Every TensorProto in the model, with a label naming where it sits."""

    def tensor_label(prefix: str, tensor: Any, index: int) -> str:
        return f"{prefix}[{tensor.name or index}]"

    def attribute(prefix: str, value: Any) -> Iterator[tuple[str, Any]]:
        where = f"{prefix}.attribute[{value.name}]"
        if value.HasField("t"):
            yield f"{where}.t", value.t
        for index, tensor in enumerate(value.tensors):
            yield f"{where}.tensors[{index}]", tensor
        if value.HasField("sparse_tensor"):
            yield from sparse(f"{where}.sparse_tensor", value.sparse_tensor)
        for index, item in enumerate(value.sparse_tensors):
            yield from sparse(f"{where}.sparse_tensors[{index}]", item)
        if value.HasField("g"):
            yield from graph(f"{where}.g", value.g)
        for index, item in enumerate(value.graphs):
            yield from graph(f"{where}.graphs[{index}]", item)

    def sparse(prefix: str, value: Any) -> Iterator[tuple[str, Any]]:
        if value.HasField("values"):
            yield f"{prefix}.values", value.values
        if value.HasField("indices"):
            yield f"{prefix}.indices", value.indices

    def nodes(prefix: str, items: Any) -> Iterator[tuple[str, Any]]:
        for index, node in enumerate(items):
            where = f"{prefix}.node[{node.name or index}]"
            for value in node.attribute:
                yield from attribute(where, value)

    def graph(prefix: str, value: Any) -> Iterator[tuple[str, Any]]:
        for index, tensor in enumerate(value.initializer):
            yield tensor_label(f"{prefix}.initializer", tensor, index), tensor
        for index, item in enumerate(value.sparse_initializer):
            name = item.values.name if item.HasField("values") else ""
            yield from sparse(f"{prefix}.sparse_initializer[{name or index}]", item)
        yield from nodes(prefix, value.node)

    if model.HasField("graph"):
        yield from graph("graph", model.graph)
    for index, function in enumerate(model.functions):
        where = f"functions[{function.domain}:{function.name or index}]"
        yield from nodes(where, function.node)
        for value in getattr(function, "attribute_proto", ()):
            yield from attribute(where, value)
    for index, info in enumerate(model.training_info):
        where = f"training_info[{index}]"
        if info.HasField("initialization"):
            yield from graph(f"{where}.initialization", info.initialization)
        if info.HasField("algorithm"):
            yield from graph(f"{where}.algorithm", info.algorithm)


def _declaration(tensor: Any, label: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for entry in tensor.external_data:
        if entry.key in entries:
            raise InteractionBenchError(f"{label}: external data key {entry.key!r} is repeated")
        entries[entry.key] = entry.value
    unknown = sorted(set(entries) - _EXTERNAL_KEYS)
    if unknown:
        raise InteractionBenchError(f"{label}: unknown external data keys {unknown}")
    if "location" not in entries:
        raise InteractionBenchError(f"{label}: external data has no location")
    return entries


def capture_onnx(path: Path) -> CapturedOnnx:
    """Read an ONNX model and its external data once and return a detached copy.

    Raises `InteractionBenchError` for a file that is not an ONNX model, for any invalid
    or missing external data, and for a model whose embedded form would exceed the 2 GiB
    protocol buffer limit that ONNX Runtime has for in-memory models.
    """
    onnx = _onnx()
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise InteractionBenchError(f"Cannot read ONNX model {path}: {error}") from error
    if len(data) > PROTOBUF_LIMIT:
        raise InteractionBenchError(f"{path.name} exceeds the 2 GiB protocol buffer limit")
    model = onnx.ModelProto()
    try:
        model.ParseFromString(data)
    except Exception as error:  # protobuf raises DecodeError and, rarely, other errors
        raise InteractionBenchError(f"{path.name} is not a valid ONNX model: {error}") from error
    if not model.HasField("graph"):
        raise InteractionBenchError(f"{path.name} is not a valid ONNX model: it has no graph")

    folder = path.parent.resolve()
    captured_files = _CapturedFiles(folder, path, data)
    tensors: list[dict[str, Any]] = []
    pending: list[tuple[Any, bytes]] = []
    total = len(data)
    for label, tensor in _tensors(onnx, model):
        external = tensor.data_location == onnx.TensorProto.EXTERNAL
        if not external:
            if len(tensor.external_data):
                raise InteractionBenchError(
                    f"{path.name} {label}: declares external data but its data_location "
                    "is not EXTERNAL"
                )
            continue
        where = f"{path.name} {label}"
        entries = _declaration(tensor, where)
        location = _location(entries["location"], where)
        if tensor.HasField("raw_data") or any(len(getattr(tensor, f)) for f in _INLINE_FIELDS):
            raise InteractionBenchError(f"{where}: has both inline and external data")
        resolved, content = captured_files.read(location, where)
        offset = _decimal(entries.get("offset", "0"), "offset", where)
        if offset > len(content):
            raise InteractionBenchError(
                f"{where}: offset {offset} lies beyond the end of {location!r}"
            )
        if "length" in entries:
            length = _decimal(entries["length"], "length", where)
            if offset + length > len(content):
                raise InteractionBenchError(
                    f"{where}: range {offset}+{length} lies beyond the end of {location!r} "
                    f"({len(content)} bytes)"
                )
        else:
            length = len(content) - offset
        expected = _expected_bytes(onnx, tensor, where)
        if length != expected:
            raise InteractionBenchError(
                f"{where}: external data holds {length} bytes; its shape and type need {expected}"
            )
        if "checksum" in entries:
            checksum = entries["checksum"]
            if _SHA1.fullmatch(checksum) is None:
                raise InteractionBenchError(f"{where}: checksum must be a SHA-1 hex digest")
            if hashlib.sha1(content).hexdigest() != checksum.lower():
                raise InteractionBenchError(
                    f"{where}: {location!r} does not match its declared SHA-1 checksum"
                )
        chunk = content[offset : offset + length]
        total += length
        if total > PROTOBUF_LIMIT:
            raise InteractionBenchError(
                f"{path.name} with its external data exceeds the 2 GiB protocol buffer limit "
                "for models loaded from memory, so it cannot be captured"
            )
        pending.append((tensor, chunk))
        tensors.append(
            {
                "tensor": label,
                "location": captured_files.names[resolved],
                "offset": offset,
                "length": length,
                "sha256": hashlib.sha256(chunk).hexdigest(),
            }
        )

    external_files = {
        captured_files.names[resolved]: {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }
        for resolved, content in captured_files.files.items()
        if captured_files.names[resolved] in {item["location"] for item in tensors}
    }
    if pending:
        for tensor, chunk in pending:
            tensor.ClearField("external_data")
            tensor.ClearField("data_location")
            tensor.raw_data = chunk
        if model.ByteSize() > PROTOBUF_LIMIT:
            raise InteractionBenchError(
                f"{path.name} with its external data exceeds the 2 GiB protocol buffer limit "
                "for models loaded from memory, so it cannot be captured"
            )
        inference = model.SerializeToString(deterministic=True)
        source = "embedded_external_data"
    else:
        inference = data
        source = "model_file_bytes"
    identity = {
        "schema": CAPTURE_SCHEMA,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "external_data": external_files,
        "external_tensors": tensors,
        "inference": {
            "source": source,
            "sha256": hashlib.sha256(inference).hexdigest(),
            "size_bytes": len(inference),
        },
        "onnx": str(getattr(onnx, "__version__", "unknown")),
    }
    return CapturedOnnx(inference, identity)
