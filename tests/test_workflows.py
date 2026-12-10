"""Every shell step of the CI workflows parses: each `run:` block is checked with `bash -n`
under the shell it runs in (the workflow's bash default unless a step names another)."""

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = sorted((Path(__file__).resolve().parents[1] / ".github" / "workflows").glob("*.yml"))
EXPRESSION = re.compile(r"\$\{\{.*?\}\}", re.DOTALL)


def _steps() -> list[tuple[str, str, str, str]]:
    found = []
    for path in WORKFLOWS:
        document: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        default = ((document.get("defaults") or {}).get("run") or {}).get("shell")
        for job_name, job in document["jobs"].items():
            job_default = ((job.get("defaults") or {}).get("run") or {}).get("shell", default)
            for number, step in enumerate(job.get("steps") or []):
                if "run" in step:
                    shell = step.get("shell", job_default) or "bash"
                    label = f"{path.name}:{job_name}:{step.get('name', number)}"
                    found.append((label, job_name, shell, step["run"]))
    return found


STEPS = _steps()


def _bash() -> str | None:
    """The bash the workflows run in: on Windows Git's bash (as the runners' `shell: bash`), not
    the WSL launcher in System32."""
    found = shutil.which("bash")
    if sys.platform == "win32" and (found is None or "system32" in found.lower()):
        git = shutil.which("git")
        candidates = [Path(git).parents[1] / "bin" / "bash.exe"] if git else []
        found = next((str(c) for c in candidates if c.is_file()), None)
    return found


def test_the_workflows_have_shell_steps():
    assert WORKFLOWS and len(STEPS) > 20


@pytest.mark.skipif(_bash() is None, reason="bash is not installed")
@pytest.mark.parametrize(("label", "job", "shell", "script"), STEPS, ids=[s[0] for s in STEPS])
def test_every_run_block_is_valid_shell(label: str, job: str, shell: str, script: str):
    assert shell.split()[0] == "bash", f"{label} runs in {shell}; every step here is bash"
    # GitHub replaces ${{ ... }} before the shell sees the script.
    text = EXPRESSION.sub("expression", script)
    bash = _bash()
    assert bash is not None
    done = subprocess.run([bash, "-n"], input=text, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, f"{label}: {done.stderr}"


# ---- every native-Godot and browser test runs in some CI gate ----------------------------------

ROOT = Path(__file__).resolve().parents[1]


def _godot_test_files() -> set[str]:
    """Test files with a test marked `godot` that is not also `external_assets` (those need
    research fixtures outside the repository and run nowhere in CI)."""
    import ast

    found = set()
    for path in [*ROOT.glob("tests/**/test_*.py"), *ROOT.glob("integrations/*/tests/test_*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module = {
            ast.unparse(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                marks = {ast.unparse(d) for d in node.decorator_list} | module
                if "pytest.mark.godot" in marks and not any("external_assets" in m for m in marks):
                    found.add(path.relative_to(ROOT).as_posix())
    return found


def _pytest_runs() -> list[tuple[str, bool, list[str]]]:
    """(job, whether the selection includes godot tests, the paths it names) of every pytest
    command in the workflows (continued lines joined)."""
    import shlex

    runs = []
    for _label, job, _shell, script in STEPS:
        text = EXPRESSION.sub("expression", script).replace("\\\n", " ")
        for line in text.splitlines():
            words = shlex.split(line, comments=True) if "pytest" in line else []
            if "pytest" not in words:
                continue
            words = words[words.index("pytest") + 1 :]
            marker = words[words.index("-m") + 1] if "-m" in words else ""
            selected = "godot" in marker and "not godot" not in marker or not marker
            paths = [w for w in words if w.startswith(("tests", "integrations"))]
            runs.append((job, selected, paths))
    return runs


def _cross_platform(job: str) -> bool:
    for path in WORKFLOWS:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = document["jobs"].get(job) or {}
        systems = ((spec.get("strategy") or {}).get("matrix") or {}).get("system") or []
        if {"macos-latest", "ubuntu-latest", "windows-latest"} <= set(systems):
            return True
    return False


def test_every_godot_test_file_runs_in_a_ci_gate():
    files = _godot_test_files()
    assert {"tests/test_evaluation_scenes.py", "tests/test_web_runtime.py"} <= files
    runs = _pytest_runs()

    def covering(name: str) -> set[str]:
        return {
            job
            for job, selected, paths in runs
            if selected and any(name == p or name.startswith(p.rstrip("/") + "/") for p in paths)
        }

    missing = sorted(name for name in files if not covering(name))
    assert not missing, f"Godot tests no CI step selects: {missing}"
    # The native viewers and the evaluated-scene replay run on every platform, installed from
    # the checkout and from the wheel (against the extracted source archive's tests).
    for name in ("tests/test_evaluation_scenes.py", "tests/test_viewers.py"):
        assert any(_cross_platform(job) for job in covering(name)), name
    assert "evaluator-installed" in covering("tests/test_evaluation_scenes.py")
    # The extracted source archive runs its own Godot and browser tests too.
    assert "source-distribution" in covering("tests/test_web_runtime.py")
