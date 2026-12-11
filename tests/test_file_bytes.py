"""Persisted JSON has the same bytes as the identities recorded before publication."""

from pathlib import Path

from interactionbench.files import json_text, write_json


def test_published_reference_bytes_match_the_manifest_hash_on_windows(tmp_path, monkeypatch):
    original = Path.write_text

    def windows_text(path, data, encoding=None, errors=None, newline=None):
        return original(
            path,
            data,
            encoding=encoding,
            errors=errors,
            newline="\r\n" if newline is None else newline,
        )

    monkeypatch.setattr(Path, "write_text", windows_text)
    document = {"reference": [1, 2], "note": "a\nb", "label": "robot é"}
    path = tmp_path / "reference.json"
    write_json(path, document)
    assert path.read_bytes() == (json_text(document) + "\n").encode("utf-8")


def test_windows_text_translation_does_not_break_outcome_reference_identity(tmp_path, monkeypatch):
    from evaluation_fixtures import write_trial

    from interactionbench.evaluation import load_evaluation_config
    from interactionbench.evaluation.context import resolve_context
    from interactionbench.execution import run_attempt

    paths = write_trial(tmp_path)
    original = Path.write_text

    def windows_text(path, data, encoding=None, errors=None, newline=None):
        return original(
            path,
            data,
            encoding=encoding,
            errors=errors,
            newline="\r\n" if newline is None else newline,
        )

    monkeypatch.setattr(Path, "write_text", windows_text)
    outcome, result = run_attempt(paths["setup"], "windows-reference")
    assert result["status"] == "completed"
    context = resolve_context(outcome, load_evaluation_config(paths["config"]))
    assert context.unsupported is None
    assert context.reference_sha256 is not None
