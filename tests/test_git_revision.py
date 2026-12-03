"""Provenance: which directories report a Git HEAD revision, and when none is reported."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from interactionbench import files
from interactionbench.files import git_revision

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
}


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, env=_GIT_ENV
    )
    return completed.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")
    root = tmp_path / "repository"
    _git("init", "-q", str(root))
    (root / "README").write_text("fixture\n")
    _git("-C", str(root), "add", "README")
    _git("-C", str(root), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "fixture")
    return root


def test_committed_checkout_reports_its_head(repository: Path) -> None:
    head = _git("-C", str(repository), "rev-parse", "HEAD")
    assert len(head) == 40
    assert git_revision(repository) == head


def test_linked_worktree_with_git_file_reports_its_head(repository: Path, tmp_path: Path) -> None:
    linked = tmp_path / "linked"
    _git("-C", str(repository), "worktree", "add", "-q", "--detach", str(linked))
    assert (linked / ".git").is_file()
    assert git_revision(linked) == _git("-C", str(linked), "rev-parse", "HEAD")


def test_nested_folder_does_not_report_parent_revision(repository: Path) -> None:
    nested = repository / "package"
    nested.mkdir()
    (nested / "module.py").write_text("value = 1\n")
    _git("-C", str(repository), "add", "package")
    _git("-C", str(repository), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "nested")
    assert git_revision(nested) is None


def test_unpacked_source_under_another_repository_does_not_report_its_revision(
    repository: Path,
) -> None:
    unpacked = repository / "third_party" / "solver-1.0"
    unpacked.mkdir(parents=True)
    (unpacked / "pyproject.toml").write_text("[project]\nname = 'solver'\n")
    assert git_revision(unpacked) is None


def test_repository_without_commits_reports_none(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")
    empty = tmp_path / "empty"
    _git("init", "-q", str(empty))
    assert git_revision(empty) is None


def test_missing_git_executable_reports_none(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files.shutil, "which", lambda name: None)
    assert git_revision(repository) is None


@pytest.fixture
def fake_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    monkeypatch.setattr(files.shutil, "which", lambda name: "/fake/bin/git")
    return root


@pytest.mark.parametrize(
    "error",
    [OSError("cannot start git"), subprocess.TimeoutExpired(["git"], 30)],
    ids=["os-error", "timeout"],
)
def test_git_invocation_failure_reports_none(
    fake_checkout: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(files.subprocess, "run", run)
    assert git_revision(fake_checkout) is None


def test_nonzero_exit_reports_none_even_with_output(
    fake_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        files.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 128, "deadbeef\n", "fatal"),
    )
    assert git_revision(fake_checkout) is None


def test_invocation_is_bounded_and_output_is_stripped(
    fake_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, "  abc123\n", "")

    monkeypatch.setattr(files.subprocess, "run", run)
    assert git_revision(fake_checkout) == "abc123"
    assert calls == [
        (
            ["/fake/bin/git", "-C", str(fake_checkout), "rev-parse", "HEAD"],
            {"capture_output": True, "text": True, "timeout": 30, "check": False},
        )
    ]


def test_directory_without_git_entry_never_invokes_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files.shutil, "which", lambda name: "/fake/bin/git")

    def run(*args, **kwargs):
        raise AssertionError("git must not run without a .git entry")

    monkeypatch.setattr(files.subprocess, "run", run)
    assert git_revision(tmp_path) is None


def test_package_git_state_does_not_attribute_untracked_or_ignored_code_to_parent(
    repository: Path,
) -> None:
    from interactionbench.plugins import git_state

    package = repository / "package"
    package.mkdir()
    module = package / "__init__.py"
    module.write_text("value = 1\n")
    assert git_state(package) is None
    _git("-C", str(repository), "add", "package")
    _git("-C", str(repository), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "package")
    assert git_state(package) == {
        "revision": _git("-C", str(repository), "rev-parse", "HEAD"),
        "dirty": False,
    }
    module.write_text("value = 2\n")
    assert git_state(package)["dirty"] is True
    (repository / ".gitignore").write_text(".venv/\n")
    installed = repository / ".venv/lib/site-packages/installed_package"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("value = 3\n")
    assert git_state(installed) is None
