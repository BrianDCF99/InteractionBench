"""The --no-skips release gate fails a session with skips, with or without a terminal."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

PASSING = "def test_passes():\n    assert True\n"
SKIPPING = (
    "import pytest\n\n"
    "def test_passes():\n    assert True\n\n"
    "def test_skipped():\n    pytest.skip('needs something absent')\n\n"
    "@pytest.mark.xfail(strict=True)\n"
    "def test_expected_failure():\n    assert False\n"
)
MODULE_SKIP = "import pytest\n\npytest.importorskip('a_module_that_is_not_installed')\n"
XFAIL_ONLY = (
    "import pytest\n\n"
    "@pytest.mark.xfail(strict=True)\n"
    "def test_expected_failure():\n    assert False\n"
)


def _session(tmp_path: Path, body: str, *options: str) -> subprocess.CompletedProcess[str]:
    project = tmp_path / "project"
    project.mkdir()
    shutil.copyfile(ROOT_CONFTEST, project / "conftest.py")
    (project / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (project / "test_probe.py").write_text(body, encoding="utf-8")
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    environment.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *options, str(project)],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "no-terminal"])
@pytest.mark.parametrize("body", [SKIPPING, MODULE_SKIP], ids=["test-skip", "module-skip"])
def test_no_skips_fails_a_session_with_skips(tmp_path: Path, terminal: bool, body: str) -> None:
    options = ["--no-skips"] if terminal else ["--no-skips", "-p", "no:terminal"]
    completed = _session(tmp_path, body, *options)
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "--no-skips: 1 selected test(s) were skipped" in completed.stdout + completed.stderr


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "no-terminal"])
@pytest.mark.parametrize("body", [PASSING, XFAIL_ONLY], ids=["passing", "xfail"])
def test_no_skips_accepts_a_session_without_skips(
    tmp_path: Path, terminal: bool, body: str
) -> None:
    options = ["--no-skips"] if terminal else ["--no-skips", "-p", "no:terminal"]
    completed = _session(tmp_path, body, *options)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "--no-skips:" not in completed.stdout + completed.stderr


def test_skips_pass_without_the_gate(tmp_path: Path) -> None:
    completed = _session(tmp_path, SKIPPING)
    assert completed.returncode == 0, completed.stdout + completed.stderr
