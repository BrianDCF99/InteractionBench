"""The actual CI wheel selector handles native path separators on every runner."""

from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import pytest
import yaml


@pytest.mark.parametrize("kind", ["windows", "posix"])
def test_actual_workflow_matches_distribution_basename_on_each_platform(kind):
    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github/workflows/verify.yml").read_text()
    )
    step = next(
        s for s in workflow["jobs"]["wheels"]["steps"] if s.get("name") == "Inspect packaged files"
    )
    script = step["run"]
    fragment = script[script.index("wheels = sorted(") : script.index("required = {")]
    path = PureWindowsPath if kind == "windows" else PurePosixPath
    wheels = [
        str(path("dist") / f"{name}-0.3.0-py3-none-any.whl")
        for name in ("interactionbench", "interactionbench_yahmp")
    ]
    context = {
        "glob": SimpleNamespace(glob=lambda pattern: wheels),
        "PurePosixPath": PurePosixPath,
        "Path": path,
    }
    exec(compile(fragment, "actual-wheel-inspector", "exec"), context)
    assert context["wheel_of"]("interactionbench") == wheels[0]
    assert context["wheel_of"]("interactionbench_yahmp") == wheels[1]


def test_actual_workflow_extracts_source_in_a_native_path_with_spaces(
    tmp_path, monkeypatch, capsys
):
    import io
    import tarfile

    workflow = yaml.safe_load(
        (Path(__file__).parents[1] / ".github/workflows/verify.yml").read_text()
    )
    step = next(
        s
        for s in workflow["jobs"]["evaluator-installed"]["steps"]
        if s.get("name", "").startswith("The extracted source archive's Godot")
    )
    script = step["run"].split("python - <<'EOF'\n", 1)[1].split("\nEOF", 1)[0]
    dist = tmp_path / "dist"
    dist.mkdir()
    with tarfile.open(dist / "interactionbench-0.3.0.tar.gz", "w:gz") as archive:
        for name in ("test_evaluation_scenes.py", "test_replay_handoff.py"):
            contents = b"# synthetic public archive fixture\n"
            info = tarfile.TarInfo("interactionbench-0.3.0/tests/" + name)
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
    temporary = tmp_path / "runner temporary with spaces"
    monkeypatch.setenv("RUNNER_TEMP", str(temporary))
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "actual-source-extraction", "exec"), {})
    tree = Path(capsys.readouterr().out.strip())
    assert tree == temporary / "source archive tree/interactionbench-0.3.0"
    assert (tree / "tests/test_replay_handoff.py").read_bytes() == contents
