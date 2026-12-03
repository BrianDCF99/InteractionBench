"""Real protobuf models, detached external weights, and actual runtime inference."""

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from interactionbench.api import InteractionBenchError
from interactionbench.onnx_capture import capture_onnx


def _model():
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "captured_inputs",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(np.array([[2.0], [3.0]], np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


def _external(tmp_path: Path, *, offset: int = 0):
    model = _model()
    tensor = model.graph.initializer[0]
    weights = tensor.raw_data
    tensor.ClearField("raw_data")
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in (("location", "weights.bin"), ("offset", str(offset)), ("length", "8")):
        tensor.external_data.add(key=key, value=value)
    payload = b"x" * offset + weights + b"tail"
    (tmp_path / "weights.bin").write_bytes(payload)
    path = tmp_path / "model.onnx"
    path.write_bytes(model.SerializeToString())
    return path, model


def _infer(data: bytes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
    return session.run(None, {"x": np.array([[2.0, 3.0]], np.float32)})[0]


def test_documentation_that_looks_like_external_data_is_not_a_reference(tmp_path: Path):
    model = _model()
    model.doc_string = "documentation: \n\x08location\x12\x09ghost.bin"
    path = tmp_path / "model.onnx"
    original = model.SerializeToString()
    path.write_bytes(original)
    captured = capture_onnx(path)
    assert captured.model_bytes == original
    assert captured.identity["external_data"] == {}
    assert captured.identity["sha256"] == hashlib.sha256(original).hexdigest()
    np.testing.assert_array_equal(_infer(captured.model_bytes), [[13.0]])


def test_external_weights_and_model_are_captured_inputs(tmp_path: Path):
    path, _ = _external(tmp_path, offset=4)
    original = path.read_bytes()
    weights = (tmp_path / "weights.bin").read_bytes()
    before = sorted(p.name for p in tmp_path.iterdir())
    captured = capture_onnx(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == before, "capture creates no staging files"
    assert captured.identity["sha256"] == hashlib.sha256(original).hexdigest()
    assert (
        captured.identity["external_data"]["weights.bin"]["sha256"]
        == hashlib.sha256(weights).hexdigest()
    )
    assert captured.identity["external_tensors"][0]["offset"] == 4
    assert captured.identity["external_tensors"][0]["length"] == 8
    assert (
        captured.identity["inference"]["sha256"] == hashlib.sha256(captured.model_bytes).hexdigest()
    )
    path.write_bytes(b"replaced")
    (tmp_path / "weights.bin").unlink()
    np.testing.assert_array_equal(_infer(captured.model_bytes), [[13.0]])


def test_reordered_protobuf_entry_fields_are_valid_external_data(tmp_path: Path):
    path, model = _external(tmp_path)
    entry = model.graph.initializer[0].external_data[0]
    normal = entry.SerializeToString()
    # Protobuf permits field 2 before field 1; a byte-pattern search misses this entry.
    reversed_fields = b"\x12\x0bweights.bin\x0a\x08location"
    assert len(normal) == len(reversed_fields)
    path.write_bytes(path.read_bytes().replace(normal, reversed_fields, 1))
    np.testing.assert_array_equal(_infer(capture_onnx(path).model_bytes), [[13.0]])


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("location", "../weights.bin", "components"),
        ("location", "/weights.bin", "relative"),
        ("location", "C:\\weights.bin", "relative"),
        ("location", "missing.bin", "missing"),
        ("offset", "-1", "nonnegative"),
        ("offset", "999", "beyond"),
        ("length", "9", "shape and type"),
        ("length", "999", "beyond"),
        ("checksum", "0" * 40, "checksum"),
        ("unknown", "value", "unknown external"),
    ],
)
def test_invalid_or_missing_external_inputs_are_refused(tmp_path: Path, key, value, match):
    path, model = _external(tmp_path)
    entries = model.graph.initializer[0].external_data
    existing = next((entry for entry in entries if entry.key == key), None)
    if existing is None:
        entries.add(key=key, value=value)
    else:
        existing.value = value
    path.write_bytes(model.SerializeToString())
    with pytest.raises(InteractionBenchError, match=match):
        capture_onnx(path)


def test_declared_checksum_and_duplicate_keys(tmp_path: Path):
    path, model = _external(tmp_path)
    model.graph.initializer[0].external_data.add(
        key="checksum", value=hashlib.sha1((tmp_path / "weights.bin").read_bytes()).hexdigest()
    )
    path.write_bytes(model.SerializeToString())
    np.testing.assert_array_equal(_infer(capture_onnx(path).model_bytes), [[13.0]])
    model.graph.initializer[0].external_data.add(key="location", value="weights.bin")
    path.write_bytes(model.SerializeToString())
    with pytest.raises(InteractionBenchError, match="repeated"):
        capture_onnx(path)


def test_symlinks_cannot_escape_the_model_folder(tmp_path: Path):
    folder = tmp_path / "model"
    folder.mkdir()
    path, _ = _external(folder)
    outside = tmp_path / "outside.bin"
    (folder / "weights.bin").rename(outside)
    (folder / "weights.bin").symlink_to(outside)
    with pytest.raises(InteractionBenchError, match="outside"):
        capture_onnx(path)


def test_nested_graphs_functions_sparse_and_training_tensors_are_captured(tmp_path: Path):
    path, model = _external(tmp_path)
    tensor = model.graph.initializer[0]
    node = helper.make_node("Constant", [], ["constant"], value=tensor)
    nested = helper.make_graph([node], "nested", [], [])
    model.graph.node.add().CopyFrom(
        helper.make_node("If", ["condition"], ["z"], then_branch=nested)
    )
    function = helper.make_function("test", "local", [], ["constant"], [node], [])
    function.attribute_proto.add().CopyFrom(helper.make_attribute("default", tensor))
    model.functions.add().CopyFrom(function)
    sparse = model.graph.sparse_initializer.add()
    sparse.values.CopyFrom(tensor)
    sparse.indices.CopyFrom(numpy_helper.from_array(np.array([[0]], np.int64), "indices"))
    sparse.dims.extend([2, 1])
    model.training_info.add().initialization.CopyFrom(nested)
    path.write_bytes(model.SerializeToString())
    captured = capture_onnx(path)
    labels = [item["tensor"] for item in captured.identity["external_tensors"]]
    assert any(".g." in item for item in labels)
    assert any("sparse_initializer" in item for item in labels)
    assert any("functions[" in item for item in labels)
    assert any("training_info[" in item for item in labels)

    def tensors(message):
        if isinstance(message, onnx.TensorProto):
            yield message
        for field, value in message.ListFields():
            if field.message_type is not None:
                for child in value if field.is_repeated else [value]:
                    yield from tensors(child)

    original_tensors = list(tensors(model))
    packed = onnx.load_model_from_string(captured.model_bytes)
    assert len(labels) == sum(t.data_location == TensorProto.EXTERNAL for t in original_tensors)
    assert all(
        t.data_location != TensorProto.EXTERNAL and not t.external_data for t in tensors(packed)
    )


def test_invalid_model_and_size_limit_are_explicit(tmp_path: Path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not a protobuf model")
    with pytest.raises(InteractionBenchError, match="valid ONNX"):
        capture_onnx(path)
    path, _ = _external(tmp_path)
    monkeypatch.setattr("interactionbench.onnx_capture.PROTOBUF_LIMIT", 1)
    with pytest.raises(InteractionBenchError, match="2 GiB"):
        capture_onnx(path)
