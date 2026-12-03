"""Every relative Markdown link and heading anchor in the release docs must resolve."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _anchor(title: str) -> str:
    text = re.sub(r"[`*_]", "", title).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _documents() -> list[Path]:
    documents = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    documents.extend(sorted((ROOT / "integrations").glob("*/README.md")))
    documents.extend(sorted((ROOT / "examples").glob("*/README.md")))
    return [path for path in documents if path.is_file()]


def test_markdown_links_and_anchors_resolve() -> None:
    documents = _documents()
    assert len(documents) >= 8
    problems = []
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for target in LINK.findall(text):
            if "://" in target or target.startswith("mailto:"):
                continue
            path_part, _, fragment = target.partition("#")
            resolved = (document.parent / path_part if path_part else document).resolve()
            if not resolved.exists():
                problems.append(f"{document.relative_to(ROOT)}: missing {target}")
                continue
            if fragment and resolved.suffix == ".md":
                headings = {
                    _anchor(h) for h in HEADING.findall(resolved.read_text(encoding="utf-8"))
                }
                if fragment not in headings:
                    problems.append(f"{document.relative_to(ROOT)}: no anchor {target}")
    assert not problems, "\n".join(problems)


def test_documented_interfaces_exist() -> None:
    """The setup, simulation, environment, and outcome pages describe importable names."""
    from interactionbench import api, environment, execution, outcomes, setup

    pages = {
        name: (ROOT / "docs" / name).read_text(encoding="utf-8")
        for name in ("setups.md", "outcomes.md", "plugins.md")
    }
    assert setup.SETUP_SCHEMA in pages["setups.md"]
    assert outcomes.OUTCOME_SCHEMA in pages["outcomes.md"]
    for name in ("Simulation", "get_state", "interactionbench.simulations"):
        assert name in pages["plugins.md"], name
    assert hasattr(api, "Simulation") and hasattr(environment, "Environment")
    assert hasattr(execution, "prepare") and hasattr(outcomes, "OutcomeReader")


def test_scene_guide_names_the_contracts_it_documents() -> None:
    from interactionbench import live, scenes, viewer

    page = (ROOT / "docs" / "scenes.md").read_text(encoding="utf-8")
    for name in (
        scenes.PHYSICAL_SCENE_SCHEMA,
        scenes.VISUAL_SCENE_SCHEMA,
        scenes.SCENE_SCHEMA,
        scenes.BUNDLE_SCHEMA,
        scenes.BUNDLE_FILE,
        scenes.ASSET_CACHE,
        "--scene",
        viewer.SCENE_REPLAY_SCHEMA,
        live.LIVE_SCHEMA,
        "interactionbench.physical_scenes",
        "interactionbench.visual_scenes",
        "physical_scene_shapes",
        *scenes.SHAPE_KINDS,
    ):
        assert name in page, name
    for name in ("PhysicalScene", "VisualScene", "Material", "StaticObject", "VisualAsset"):
        assert hasattr(scenes, name) and name in page, name
    # The rejected copy-a-setup workflow is gone from every public guide.
    for document in _documents():
        assert "add-scene" not in document.read_text(encoding="utf-8"), document
