"""docs/manifest.example.json stays in step with what tools/ib_manifest.load() requires (keys
only: its folders are fake)."""

import json
from pathlib import Path

from evaluator_paths import REPO

EXAMPLE = REPO / "docs" / "evaluator" / "manifest.example.json"


def test_the_example_manifest_has_every_key_the_loader_requires():
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert {"retargeters", "controllers", "runs"} <= set(doc) and isinstance(
        doc.get("missing", {}), dict
    )
    for r in doc["runs"]:
        assert {"clip", "retargeter", "import", "model", "outcomes"} <= set(r)
        assert r["retargeter"] in doc["retargeters"] and r["outcomes"]
        for p in (r["import"], r["model"], *r["outcomes"]):
            assert (
                not Path(p).is_absolute() and ".." not in Path(p).parts
            )  # relative to the manifest's folder
