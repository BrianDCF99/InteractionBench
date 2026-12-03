import json
import sys
from types import ModuleType

from interactionbench.plugins import code_identity


def test_converter_identity_tracks_code_without_machine_paths(tmp_path, monkeypatch):
    module = ModuleType("fixture_converter")
    source = tmp_path / "converter.py"
    source.write_text("version = 1\n")
    module.__file__ = str(source)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    first = code_identity(module.__name__)
    source.write_text("version = 2\n")
    second = code_identity(module.__name__)
    assert first["module_sha256"] != second["module_sha256"]
    assert first["source_sha256"] != second["source_sha256"]
    assert str(tmp_path) not in json.dumps(second)
