"""The evaluator migration is complete and reachable: every one of the 186 files the evaluator
repository tracked at the pinned commit is accounted for, every Python definition it had still
exists, every command, tool and packaged resource is reachable through the installed interfaces,
and the capability matrix names every feature."""

import ast
import fnmatch
import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAP = json.loads((ROOT / "docs" / "evaluator" / "migration-map.json").read_text())
MATRIX = (ROOT / "docs" / "evaluator" / "capabilities.md").read_text()
COMMANDS = (
    "run", "convert", "convert-ib", "verify-adapter", "report", "compare-models", "verify-all",
    "crosscheck", "export-long", "export-summary", "check-scenarios", "summary", "new-scenario",
    "serve", "export-site", "list-metrics", "cite", "metrics-table", "synth",
)  # fmt: skip


def test_the_map_accounts_for_every_tracked_file_once():
    assert MAP["schema"] == "interactionbench.evaluator-migration-map.v1"
    assert MAP["commit"] == "cb234b908e4677ad204c33e7db40420b3a6b2fc8"
    sources = [record["source"] for record in MAP["files"]]
    assert len(sources) == 186 and len(set(sources)) == 186
    assert MAP["commands"] == list(COMMANDS)
    for record in MAP["files"]:
        assert re.fullmatch(r"[0-9a-f]{64}", record["source_sha256"])
        assert record["status"] in ("transferred", "consolidated"), record
        if record["status"] == "consolidated":
            assert record["reason"], record
        for path in record["integrated"]:
            assert (ROOT / path).is_file(), f"{record['source']} -> {path} is missing"


def _definitions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }


@pytest.mark.parametrize(
    "record",
    [r for r in MAP["files"] if r.get("definitions")],
    ids=lambda r: r["source"],
)
def test_every_source_definition_still_exists(record):
    """No function, class or test of the evaluator was dropped or renamed away."""
    present = _definitions(ROOT / record["integrated"][0])
    missing = sorted(set(record["definitions"]) - present)
    assert not missing, f"{record['source']}: missing {missing}"


def _package_data() -> dict[str, list[str]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return project["tool"]["setuptools"]["package-data"]


def _is_package_data(path: str) -> bool:
    """Whether a file below src/ is installed: a module of a package, or matched by a
    package-data pattern of its package."""
    relative = Path(path).relative_to("src")
    if relative.suffix == ".py":
        return (ROOT / "src" / relative.parent / "__init__.py").is_file()
    for package, patterns in _package_data().items():
        folder = Path(*package.split("."))
        if folder in relative.parents:
            inner = relative.relative_to(folder).as_posix()
            if any(fnmatch.fnmatch(inner, pattern) for pattern in patterns):
                return True
    return False


@pytest.mark.parametrize(
    "record", [r for r in MAP["files"] if r["installed"]], ids=lambda r: r["source"]
)
def test_installed_files_are_package_data(record):
    for path in record["integrated"]:
        assert path.startswith("src/") and _is_package_data(path), path


def test_runtime_resources_are_found_from_the_installed_package():
    from evalkit import resources

    for folder in (
        resources.CONFIG_DIR,
        resources.ROBOTS_DIR,
        resources.WEB_DIR,
        resources.PROTOTYPE_DIR,
        resources.PRESETS_DIR,
        resources.TOOLS_DIR,
        resources.THIRD_PARTY_DIR,
        resources.SCENARIOS_DIR,
    ):
        assert folder.is_dir() and folder.is_relative_to(resources.PACKAGE_DIR)
    for name in ("index.html", "demo_page.js", "builder.html", "overview.html", "rules_core.js"):
        assert (resources.WEB_DIR / name).is_file()
    assert (resources.THIRD_PARTY_DIR / "NOTICE.md").is_file()
    assert (resources.THIRD_PARTY_DIR / "LICENSE").is_file()


def test_every_command_runs_through_both_entry_points(capsys):
    from evalkit.entry import main
    from interactionbench.cli import main as interactionbench

    for command in COMMANDS:
        with pytest.raises(SystemExit) as stop:
            main([command, "--help"])
        assert stop.value.code == 0, command
        assert interactionbench(["metrics", command, "--help"]) == 0, command
    capsys.readouterr()


def test_every_tool_runs_through_the_tool_entry_point(capsys):
    from evalkit.entry import tool
    from evalkit.tools.__main__ import TOOLS

    upstream = {
        Path(r["source"]).stem
        for r in MAP["files"]
        if r["kind"] == "tool" and r["source"].endswith(".py")
    }
    modules = {module for module, _ in TOOLS.values()}
    assert upstream == modules  # every tool script is reachable by name
    for name in TOOLS:
        try:
            code = tool([name, "--help"])
        except SystemExit as stop:
            code = int(stop.code or 0)
        assert code == 0, name
    capsys.readouterr()


def test_the_capability_matrix_names_every_command_tool_and_page():
    from evalkit.tools.__main__ import SCRIPTS, TOOLS

    for command in COMMANDS:
        assert f"`evalkit {command}`" in MATRIX, command
    for name in TOOLS:
        assert f"`evalkit-tool {name}`" in MATRIX, name
    for script in SCRIPTS:
        assert script in MATRIX, script
    for feature in ("Library", "Rules", "Viewer", "Results", "Scenario builder", "Overview"):
        assert feature in MATRIX, feature
    for route in ("/api/runs", "/sets/NAME/", "/api/evaluate", "api/apply", "api/validate"):
        assert route in MATRIX, route
    assert "not_implemented" in MATRIX  # the inherited unimplemented scientific metrics


def test_the_six_unimplemented_registry_metrics_are_reported_as_inherited():
    """The generic registry marks six metrics not implemented (inherited from the evaluator, not a
    migration omission); the InteractionBench physics section measures related quantities
    separately, which the matrix says."""
    from evalkit.registry import load_registry

    registry = load_registry()
    absent = sorted(k for k, v in registry.items() if v.get("status") == "not_implemented")
    assert len(registry) == 36 and absent == sorted(
        [
            "mpjpe",
            "local_tracking_error",
            "contact_force_symmetry",
            "contact_force_profile",
            "terrain_adaptation",
            "object_displacement_error",
        ]
    )
    for key in absent:
        assert f"`{key}`" in MATRIX, key


def test_the_upstream_guide_is_labelled_and_points_to_installed_commands(capsys):
    """The evaluator's README is kept as the upstream reference: a note at its top says so and
    maps its source-repository commands to ones that run from an installation, and those exist
    (extras, tools, the resources module); the integrated tools' help names installed commands."""
    import tomllib

    from evalkit.entry import tool
    from evalkit.tools.__main__ import TOOLS

    text = (ROOT / "docs" / "evaluator" / "README.md").read_text()
    note = text.split("Everything below this note is the upstream text, unchanged.", 1)[0]
    assert "**Upstream reference.**" in note and '".[ib-web]"' in note
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    for extra in re.findall(r"interactionbench\[([a-z-]+)\]", note) + re.findall(
        r"'\.\[([a-z,-]+)\]'", note
    ):
        for name in extra.split(","):
            assert name in extras, name
    for name in re.findall(r"`evalkit-tool ([a-z][a-z0-9-]*)", note):
        assert name in TOOLS, name
    assert "evaluation.md" in note and "capabilities.md" in note
    with pytest.raises(SystemExit):
        tool(["ib-demo", "--help"])
    help_text = capsys.readouterr().out
    assert (
        "evalkit-tool ib-demo check" in help_text
        and "python tools/ib_demo.py check" not in help_text
    )
    assert ".[ib-web]" not in help_text and "interactionbench[evaluation-web]" in help_text


# Inherited prototype controls: (what the matrix calls it, file in src/evalkit, text of it there).
INHERITED = (
    ("`dance` scenario", "scenarios/dance.yaml", "tuned: false"),
    ("`high_five` interaction type", "configs/interaction_types.yaml", "{id: high_five, name: High-five, stub: true}"),  # noqa: E501
    ("**Share of the window**", "web/metrics_prototype/js/42_rules_page.js", 'type: share ? "distance_share" : "distance_duration"'),  # noqa: E501
    ("**Your metrics**", "web/metrics_prototype/js/43_rules_metrics.js", "evalkit does not compute them"),  # noqa: E501
    ("Physical metric pills", "web/metrics_prototype/js/43_rules_metrics.js", "CONFIG.bank.physics.map((x) => h(\"button\", { class: \"mpill pick\", disabled: true"),  # noqa: E501
    ("**Add your own clip**", "web/metrics_prototype/js/26_sources.js", "\"Add your own clip\""),
    ("Data source **Other** form", "web/metrics_prototype/js/26_sources.js", "Nothing is saved: this form only shows what a source needs."),  # noqa: E501
    ("Define tab (`#define`, hidden from the tab bar)", "web/metrics_prototype/config/tabs.json", "define"),  # noqa: E501
    ("**Policy** (example names)", "configs/viewer_options.yaml", "EXAMPLE names from the mockup"),
    ("**Keep all viewers on the same frame**", "web/metrics_prototype/js/32_viewer_page.js", "one timeline drives every viewer for now"),  # noqa: E501
    ("**Human mocap values** export box", "web/metrics_prototype/js/47_results_page.js", "None: the reports hold no per-metric human values."),  # noqa: E501
    ("**Model-drafted scenario (NOT CONNECTED)**", "web/builder.html", "Model-drafted scenario &mdash; NOT CONNECTED"),  # noqa: E501
    ("**Live view (not connected)** tab", "web/overview.html", "Live view (not connected)"),
    ("needs a rerun, which is not connected yet", "web/metrics_prototype/js/42_rules_page.js", "needs a rerun, which is not connected yet"),  # noqa: E501
)  # fmt: skip


@pytest.mark.parametrize(("name", "source", "text"), INHERITED, ids=[i[0] for i in INHERITED])
def test_the_matrix_accounts_for_every_inherited_prototype_control(name, source, text):
    """Each inherited interface remains accounted for, including implemented replacements.

    Share-of-window behavior is verified through its backend, page and downloaded-file tests;
    its old unavailable caption must not survive as a fake source-string compatibility marker.
    """
    inherited = MATRIX.split("## Inherited prototype controls", 1)[1].split("\n## ", 1)[0]
    assert name in inherited, name
    assert text in (ROOT / "src" / "evalkit" / source).read_text(encoding="utf-8"), source


def test_the_rules_apply_is_listed_as_an_integrated_operation():
    """The Rules tab's Apply is a working operation of the results page (not a prototype), with
    the tests that drive it."""
    row = next(
        line for line in MATRIX.splitlines() if line.startswith("| **Rules: Apply to clip**")
    )
    assert row.rstrip().endswith("| integrated (new in the integration) |")
    for test in (
        "test_rules_apply_recomputes_every_run_of_the_clip",
        "test_the_rules_tab_apply_drives_viewer_results_and_export",
        "test_the_rules_tab_applies_a_scenario_in_the_browser",
    ):
        assert test in row, test
