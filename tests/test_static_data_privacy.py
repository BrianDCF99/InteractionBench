"""Redacting Windows paths must preserve generated JSON and JavaScript syntax."""

import json

import pytest

from interactionbench.evaluation.redact import redact_text
from interactionbench.evaluation.static_site import _public_data


@pytest.mark.parametrize("suffix", [".json", ".js"])
def test_generated_site_data_redacts_values_before_serializing(suffix):
    data = {
        "path": r"C:\private\data\clip1137.pkl",
        "nested": {"location": r"\\machine\share\private\motion.npz"},
        "message": 'A quoted "reference"; backslash \\ and newline\nare data.',
        "unit": "m/s",
        "frames": [0, 1, 2],
    }
    prefix = "window.OVERVIEW = " if suffix == ".js" else ""
    ending = ";\n" if prefix else "\n"
    original = prefix + json.dumps(data) + ending
    output = _public_data(original, suffix, ())
    restored = json.loads(output[len(prefix) :].rstrip().removesuffix(";"))
    assert restored["path"] == "…/clip1137.pkl"
    assert restored["nested"]["location"] == "…/motion.npz"
    assert restored["message"] == data["message"]
    assert restored["frames"] == data["frames"] and restored["unit"] == "m/s"
    assert "private" not in output and "machine" not in output


def test_known_windows_root_keeps_a_portable_redacted_separator():
    root = r"C:\Users\Researcher"
    assert redact_text(root + r"\secret", [root]) == "…/secret"


def test_static_javascript_code_is_preserved():
    code = 'const route = /\\/api\\/[^/]+/; const units = "m/s";\n'
    assert _public_data(code, ".js", ()) == code
