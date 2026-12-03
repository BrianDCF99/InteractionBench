"""Repository-wide pytest configuration: markers and the no-skip release gate."""

import sys

import pytest

_GATE = "interactionbench-no-skips"


class _SkipGate:
    """Collect skipped tests and collectors from their reports, independent of any reporter.

    Expected failures (`xfail`) are reported as skipped by pytest but are not skips.
    """

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def _record(self, report: pytest.CollectReport | pytest.TestReport) -> None:
        if report.skipped and not hasattr(report, "wasxfail"):
            self.skipped.append(report.nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._record(report)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        self._record(report)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--no-skips",
        action="store_true",
        default=False,
        help="fail the session when any selected test is skipped",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "external_assets: needs research fixtures outside the repository"
    )
    config.addinivalue_line("markers", "godot: needs a Godot 4 executable")
    config.addinivalue_line("markers", "docker: needs a Docker engine and a built image")
    if config.getoption("--no-skips") and not config.pluginmanager.has_plugin(_GATE):
        config.pluginmanager.register(_SkipGate(), _GATE)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    gate = session.config.pluginmanager.get_plugin(_GATE)
    if (
        not isinstance(gate, _SkipGate)
        or not gate.skipped
        or session.exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED)
    ):
        return
    message = f"--no-skips: {len(gate.skipped)} selected test(s) were skipped; failing the session"
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(message, red=True)
    else:
        print(message, file=sys.stderr)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
