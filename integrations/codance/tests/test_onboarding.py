"""Fresh installed-wheel humanoid workflow, including a real headless Godot live/replay."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from interactionbench.outcomes import OutcomeReader
from interactionbench.viewer import export_replay

GODOT_PROBE = """extends SceneTree
func _initialize():
    var viewer = load("res://viewer.tscn").instantiate()
    root.add_child.call_deferred(viewer)
    await process_frame
    var live = viewer.location.begins_with("ws://")
    var deadline = Time.get_ticks_msec() + 90000
    while (not viewer.terminal if live else viewer.frames.is_empty()):
        await process_frame
        if Time.get_ticks_msec() > deadline:
            quit(2)
            return
    if not live:
        viewer._seek(float(viewer.frames[-1].time_s))
    var bodies = 0
    for actor in viewer.actor_bodies:
        bodies += viewer.actor_bodies[actor].size()
    var report = {"ok": viewer.degraded.is_empty() and viewer.scene_error.is_empty()
                  and bodies == 60 and viewer.last_tick == 1940,
                  "bodies": bodies, "tick": viewer.last_tick, "scene": viewer.scene_identity,
                  "degraded": viewer.degraded, "scene_error": viewer.scene_error}
    var output = FileAccess.open(OS.get_environment("IB_ONBOARDING_REPORT"), FileAccess.WRITE)
    output.store_string(JSON.stringify(report))
    output.close()
    quit(0 if report.ok else 1)
"""


@pytest.mark.godot
def test_fresh_humanoid_install_live_and_relocated_replay(tmp_path):
    """No user-specific asset paths: every input comes from the wheel or pinned download."""
    godot = os.environ.get("GODOT") or shutil.which("godot")
    if not godot:
        pytest.skip("Install Godot and set GODOT")
    project = Path(__file__).resolve().parents[3] / "src" / "interactionbench" / "godot"
    work = tmp_path / "fresh user with spaces"
    work.mkdir()
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    def run(*args):
        process = subprocess.run(
            [sys.executable, *args],
            cwd=work,
            env=environment,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        assert "SCRIPT ERROR" not in process.stderr
        return process

    run("-m", "interactionbench_codance.demo", "--headless", "--run-id", "first")
    setup = work / "runs/codance-waltz/setup.json"
    first = setup.parent / "runs/first"
    assert OutcomeReader(first).metadata()[1]["last_verified_tick"] == 1940
    repeated = run("-m", "interactionbench_codance.demo", "--headless", "--run-id", "repeat")
    assert "Downloading" not in repeated.stderr
    probe = work / "probe.gd"
    probe.write_text(GODOT_PROBE, encoding="utf-8")
    registry = work / "viewers.toml"
    argv = [
        godot,
        "--headless",
        "--path",
        str(project),
        "--script",
        str(probe),
        "--",
        "--source",
        "{source}",
        "--g1-glb",
        str(setup.parent / "g1.glb"),
    ]
    registry.write_text("[viewers.smoke]\nargv = " + json.dumps(argv) + "\n", encoding="utf-8")
    reports = []
    for mode in ("live", "replay"):
        report = work / f"{mode}.json"
        environment["IB_ONBOARDING_REPORT"] = str(report)
        if mode == "live":
            result = run(
                "-c",
                "from interactionbench.cli import main; raise SystemExit(main())",
                "run",
                str(setup),
                "--run-id",
                "live",
                "--viewer",
                "smoke",
                "--registry",
                str(registry),
            )
            assert json.loads(result.stdout)["result"]["last_verified_tick"] == 1940
        else:
            exported = work / "exported"
            exported.mkdir()
            replay = exported / "replay.json"
            export_replay(setup.parent / "runs/live", replay)
            moved = work / "moved replay"
            shutil.move(str(exported), str(moved))
            run(
                "-c",
                "from interactionbench.cli import main; raise SystemExit(main())",
                "view",
                str(moved / "replay.json"),
                "--viewer",
                "smoke",
                "--registry",
                str(registry),
            )
        deadline = time.monotonic() + 30
        while not report.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert report.exists(), f"Godot did not report {mode}"
        data = json.loads(report.read_text())
        assert data["ok"], data
        reports.append(data)
    assert reports[0]["scene"] == reports[1]["scene"] == "default"
