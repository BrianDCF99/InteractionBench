"""Large report redaction must not turn every field into filesystem work."""

from pathlib import Path

from interactionbench.evaluation.redact import redact, redact_text


def test_a_large_report_resolves_each_configured_root_once(tmp_path, monkeypatch):
    root = tmp_path / "private results with spaces"
    rows = [
        {"source": str(root / f"trial{i}.json"), "unit": "m/s", "value": i} for i in range(1000)
    ]
    # Warm the process defaults through the public API before observing the
    # configured root. No timing assumption depends on this machine's disk.
    redact_text("")
    resolve = Path.resolve
    reads = []

    def counted(path, *args, **kwargs):
        if path == root:
            reads.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counted)
    result = redact({str(root / "index.json"): rows}, [root])
    assert result == {
        "…/index.json": [
            {"source": f"…/trial{i}.json", "unit": "m/s", "value": i} for i in range(1000)
        ]
    }
    assert reads == [root]
    assert rows[0]["source"] == str(root / "trial0.json")


def test_a_new_document_resolves_a_relative_root_again(tmp_path, monkeypatch):
    redact_text("")
    for name in ("first study with spaces", "second study with spaces"):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.chdir(directory)
        result = redact({"source": str(directory / "receipt.json")}, [Path(".")])
        assert result == {"source": "…/receipt.json"}
