"""Integrity of the integrated evaluation: what a configuration means, which inputs identify a
result, when a stored result may be reused, and how interruption, concurrency and crashes end."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

import yaml  # noqa: E402
from evaluation_fixtures import write_trial  # noqa: E402

from interactionbench import cli  # noqa: E402
from interactionbench.evaluation import (  # noqa: E402
    EvaluationConfigError,
    artifacts,  # noqa: E402
    evaluate,
    load_evaluation_config,
    run_and_evaluate,
)
from interactionbench.evaluation.context import source_clip  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402
from interactionbench.locks import LockTimeout, file_lock  # noqa: E402


@pytest.fixture(scope="module")
def trial(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    paths = write_trial(tmp_path_factory.mktemp("integrity") / "with spaces")
    outcome, result = run_attempt(paths["setup"], "pd")
    assert result["status"] == "completed"
    return {**paths, "outcome": outcome}


def _config(base: dict[str, Path], name: str, **changes: Any) -> Path:
    document = yaml.safe_load(base["config"].read_text())
    document["name"] = name
    document.setdefault("options", {})["plots"] = False
    for key, value in changes.items():
        if value is None:
            document.pop(key, None)
        else:
            document[key] = value
    path = base["config"].parent / f"{name}.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


# ---- what a configuration means ----------------------------------------------------------------


def test_bare_names_are_built_in_even_beside_a_same_named_folder(trial: dict[str, Path]):
    folder = trial["config"].parent
    (folder / "handshake").mkdir(exist_ok=True)
    (folder / "g1_mjlab").mkdir(exist_ok=True)
    config = load_evaluation_config(
        _config(trial, "builtin", scenario="handshake", robot="g1_mjlab")
    )
    assert config.scenario == "handshake" and config.robot == "g1_mjlab"
    explicit = load_evaluation_config(_config(trial, "explicit", scenario="./handshake.yaml"))
    assert explicit.scenario == (folder / "handshake.yaml").resolve()


def test_unknown_built_in_names_and_bad_selections_fail_before_any_trial(
    trial: dict[str, Path], tmp_path: Path
):
    for changes, message in (
        ({"robot": "no_such_robot"}, "No packaged robot profile"),
        ({"scenario": "no_such_scenario"}, "No packaged scenario"),
        ({"metrics": "no_such_metric"}, "unknown metric or preset"),
        ({"keypoint_profiles": ["nope"]}, "Unknown keypoint profiles"),
    ):
        config = _config(trial, "preflight", **changes)
        runs = tmp_path / "runs-preflight"
        setup = json.loads(trial["setup"].read_text())
        moved = trial["setup"].with_name("setup-preflight.json")
        moved.write_text(json.dumps({**setup, "runs": str(runs)}))
        with pytest.raises(EvaluationConfigError, match=message):
            run_and_evaluate(moved, "never", config)
        assert not runs.exists()  # no simulation ran, no outcome was reserved
        code = cli.main(
            ["run", str(moved), "--run-id", "never", "--evaluate", "--evaluation-config",
             str(config)]
        )  # fmt: skip
        assert code == 2 and not runs.exists()


def test_zero_thresholds_are_valid_like_the_report_command(trial: dict[str, Path]):
    config = load_evaluation_config(
        _config(trial, "zero", options={"theta_m_s": 0, "contact_tolerance_cm": 0, "plots": False})
    )
    assert config.options["theta_m_s"] == 0.0 and config.options["contact_tolerance_cm"] == 0.0
    result = evaluate(trial["outcome"], config)
    assert result.status == "completed", result.reason
    report = json.loads((result.directory / "report.json").read_text())
    assert report[0]["result"]["meta"]["skating_theta_m_s"] == 0.0


# ---- which inputs identify a result ------------------------------------------------------------


def test_editing_a_scenario_file_in_place_gives_a_new_result_with_its_settings(
    trial: dict[str, Path],
):
    from evalkit.resources import SCENARIOS_DIR

    scenario = trial["config"].parent / "my handshake.yaml"
    text = (SCENARIOS_DIR / "handshake.yaml").read_text()
    scenario.write_text(text)
    config = _config(trial, "own-scenario", scenario="my handshake.yaml", clip="clip-x9")
    first = evaluate(trial["outcome"], config)
    assert first.status == "completed", first.reason
    assert first.record["results"]["curves"]["status"] == "available"  # an unknown clip ID
    tau = yaml.safe_load(text)["trigger"]["tau_m"]
    scenario.write_text(text.replace(f"tau_m: {tau}", "tau_m: 0.5"))
    second = evaluate(trial["outcome"], config)
    assert second.status == "completed" and not second.reused
    assert second.evaluation_id != first.evaluation_id
    for result, expected in ((first, tau), (second, 0.5)):
        report = json.loads((result.directory / "report.json").read_text())
        assert report[0]["result"]["scenario"]["tau_m"] == expected
        curves = json.loads((result.directory / "gap_curves.json").read_text())
        assert curves["clip_id"] == "clip-x9"
    assert (second.directory / "inputs" / "scenario.yaml").read_text() == scenario.read_text()


def test_a_scenario_named_by_a_clips_catalogue_is_read_beside_it_and_identified(
    trial: dict[str, Path],
):
    from evalkit.resources import SCENARIOS_DIR

    folder = trial["config"].parent / "catalogue"
    folder.mkdir(exist_ok=True)
    (folder / "scenarios").mkdir(exist_ok=True)
    scenario = folder / "scenarios" / "shake.yaml"
    scenario.write_text((SCENARIOS_DIR / "handshake.yaml").read_text())
    (folder / "clips.yaml").write_text(
        "clips:\n  shake-1:\n    scenario: scenarios/shake.yaml\n    trigger: {k_frames: 4}\n"
    )
    config = _config(
        trial, "catalogue", scenario=None, clip="shake-1", clips_config="catalogue/clips.yaml"
    )
    first = evaluate(trial["outcome"], config)
    assert first.status == "completed", first.reason
    inputs = first.record["inputs"]
    assert set(inputs) == {"robot_config", "clips_config", "scenario"}
    report = json.loads((first.directory / "report.json").read_text())
    assert report[0]["result"]["scenario"]["k_frames"] == 4  # the catalogue's override
    scenario.write_text(scenario.read_text().replace("margin_m: 0.05", "margin_m: 0.06"))
    second = evaluate(trial["outcome"], config)
    assert second.evaluation_id != first.evaluation_id and not second.reused
    report = json.loads((second.directory / "report.json").read_text())
    assert report[0]["result"]["scenario"]["margin_m"] == 0.06
    missing = _config(
        trial, "catalogue-miss", scenario=None, clip="other", clips_config="catalogue/clips.yaml"
    )
    failed = evaluate(trial["outcome"], missing)
    assert failed.status == "failed" and "not in the clips catalogue" in str(failed.reason)


def test_a_valid_result_is_not_reused_once_an_input_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = write_trial(tmp_path / "mutable")
    outcome, _ = run_attempt(paths["setup"], "pd")
    config = _config(paths, "mutable")
    first = evaluate(outcome, config)
    assert first.status == "completed" and evaluate(outcome, config).reused
    # the model bundle changes after a valid evaluation: never answered from the stored result
    (paths["model"].parent / "notes.txt").write_text("an added file changes the bundle")
    after = evaluate(outcome, config)
    assert after.status == "failed" and not after.reused and "bundle" in str(after.reason)
    (paths["model"].parent / "notes.txt").unlink()
    assert evaluate(outcome, config).reused
    # the robot profile changes: a new identity
    robot = paths["robot"]
    robot.write_text(robot.read_text().replace("default_radius_m: 0.05", "default_radius_m: 0.06"))
    changed = evaluate(outcome, config)
    assert changed.status == "completed" and changed.evaluation_id != first.evaluation_id
    # the evaluator's own code changes: a new identity
    real = artifacts.evaluator_identity()
    monkeypatch.setattr(artifacts, "evaluator_identity", lambda: {**real, "code_sha256": "0" * 64})
    recoded = evaluate(outcome, config)
    assert recoded.evaluation_id != changed.evaluation_id and not recoded.reused


WITHOUT_TRIMESH = """\
import json, sys
sys.modules["trimesh"] = None  # this process cannot import trimesh, as without the web extra
from interactionbench.evaluation import evaluate
result = evaluate(sys.argv[1], sys.argv[2])
model = result.record["results"]["viewer"]["model"]
print(json.dumps({"id": result.evaluation_id, "reused": result.reused, "status": result.status,
                  "model": model, "runtime": result.record["identity"]["evaluator"]["runtime"]}))
"""


def _without_trimesh(outcome: Path, config: Path) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-c", WITHOUT_TRIMESH, str(outcome), str(config)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout.strip().splitlines()[-1]))


def test_a_result_made_without_an_optional_extra_is_not_reused_once_it_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The runtime is part of the evaluation identity: a result computed where trimesh could not
    be imported (no model meshes) is reused there, but once trimesh can be imported, or a
    dependency's version changes, the next evaluation is a new identity that makes what is now
    possible (the GLB of the model's group-2 mesh) without `force`. The earlier result stays
    exactly as it was, nothing is quarantined, and each environment reuses its own result."""
    pytest.importorskip("trimesh")
    from evaluation_fixtures import MESH_MJCF

    paths = write_trial(tmp_path / "mesh trial", mjcf=MESH_MJCF)
    outcome, _ = run_attempt(paths["setup"], "pd")
    config = _config(paths, "glb", options={"plots": False, "frames": False})
    degraded = _without_trimesh(outcome, config)
    assert degraded["status"] == "completed" and not degraded["reused"]
    assert degraded["model"]["status"] == "not_available"
    assert "trimesh is not installed" in degraded["model"]["reason"]
    assert degraded["runtime"]["capabilities"]["model_glb"] == "not_available: trimesh"
    assert _without_trimesh(outcome, config)["reused"]  # idempotent where trimesh is missing
    folder = outcome / "evaluations" / f"glb-{degraded['id'][:16]}"
    before = (folder / "evaluation.json").read_bytes()
    # trimesh can be imported now: a new identity, the model's meshes exported, no force needed
    full = evaluate(outcome, config)
    assert full.status == "completed" and not full.reused and full.evaluation_id != degraded["id"]
    model = full.record["results"]["viewer"]["model"]
    assert model == {"status": "available", "file": "model.glb", "mesh_group": 2}
    assert (full.directory / "viewer" / "model.glb").read_bytes()[:4] == b"glTF"
    assert full.record["identity"]["evaluator"]["runtime"]["capabilities"]["model_glb"] == (
        "available"
    )
    assert evaluate(outcome, config).reused
    # the degraded result is immutable and still valid; nothing was replaced or quarantined
    assert (folder / "evaluation.json").read_bytes() == before
    assert artifacts.verify_outputs(folder, json.loads(before)) == []
    assert not (outcome / "evaluations" / ".quarantine").exists()
    # the identity is computed on every call: in this process, without trimesh again, the
    # degraded environment's own result is the one reused
    import evalkit.third_party.ib_viewer as viewer_package

    monkeypatch.setitem(sys.modules, "trimesh", None)
    monkeypatch.delitem(sys.modules, "evalkit.third_party.ib_viewer.visuals", raising=False)
    monkeypatch.delattr(viewer_package, "visuals", raising=False)
    again = evaluate(outcome, config)
    assert again.reused and again.evaluation_id == degraded["id"]
    monkeypatch.undo()
    assert evaluate(outcome, config).evaluation_id == full.evaluation_id
    # an upgraded dependency is a new runtime: computed again, never answered from the old one
    real = artifacts.distribution_version
    monkeypatch.setattr(
        artifacts,
        "distribution_version",
        lambda name: "99.0.0" if name == "numpy" else real(name),
    )
    upgraded = evaluate(outcome, config)
    assert upgraded.status == "completed" and not upgraded.reused
    assert upgraded.evaluation_id not in (full.evaluation_id, degraded["id"])
    runtime = upgraded.record["identity"]["evaluator"]["runtime"]
    assert runtime["distributions"]["numpy"] == "99.0.0"
    assert evaluate(outcome, config).reused
    assert not (outcome / "evaluations" / ".quarantine").exists()


def test_force_re_evaluates_and_keeps_the_replaced_result(trial: dict[str, Path]):
    config = _config(trial, "forced")
    first = evaluate(trial["outcome"], config)
    forced = evaluate(trial["outcome"], config, force=True)
    assert forced.status == "completed" and not forced.reused
    assert forced.evaluation_id == first.evaluation_id
    assert "explicit re-evaluation" in forced.record["replaced"]["reason"]
    kept = (
        trial["outcome"]
        / "evaluations"
        / ".quarantine"
        / forced.record["replaced"]["quarantined_as"]
    )
    assert (kept / "evaluation.json").is_file()


def test_the_default_clip_is_the_source_motion_not_the_run(trial: dict[str, Path], tmp_path):
    receipt = trial["import"] / "import-receipt.json"
    label = source_clip(receipt, "ab" * 32)
    assert label == "synthetic-abababab"
    document = json.loads(receipt.read_text())
    weird = tmp_path / "receipt.json"
    weird.write_text(json.dumps({**document, "source": {"name": "../../My Clip (1).pkl"}}))
    assert source_clip(weird, "cd" * 32) == "My_Clip__1-cdcdcdcd"
    weird.write_text("{}")
    assert source_clip(weird, "ef" * 32) == "motion-efefefef"


# ---- interruption, concurrency and crashes ------------------------------------------------------


def test_an_interrupted_evaluation_is_recorded_as_cancelled_and_retried(
    trial: dict[str, Path], monkeypatch: pytest.MonkeyPatch
):
    from interactionbench.evaluation import engine

    config = _config(trial, "interrupted")

    def interrupt(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(engine, "run_metrics", interrupt)
    with pytest.raises(KeyboardInterrupt):
        evaluate(trial["outcome"], config)
    folders = list((trial["outcome"] / "evaluations").glob("interrupted-*"))
    assert len(folders) == 1
    record = json.loads((folders[0] / "evaluation.json").read_text())
    assert record["status"] == "cancelled" and record["outputs"] == {}
    assert "interrupted" in record["reason"]
    assert not list((trial["outcome"] / "evaluations").glob(".staging-*"))
    monkeypatch.undo()
    retried = evaluate(trial["outcome"], config)
    assert retried.status == "completed" and not retried.reused


def test_a_lock_held_by_a_killed_process_is_released_by_the_system(tmp_path: Path):
    lock = tmp_path / "held lock" / ".x.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import sys, time
            from pathlib import Path
            from interactionbench.locks import file_lock
            with file_lock(Path({str(lock)!r}), 30):
                print("held", flush=True)
                time.sleep(60)
        """)],
        stdout=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(LockTimeout), file_lock(lock, 0.3):
            pass
        holder.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
        holder.wait(10)
        started = time.monotonic()
        with file_lock(lock, 10) as free:
            assert free
        assert time.monotonic() - started < 5
    finally:
        if holder.poll() is None:
            holder.kill()
    assert lock.is_file()  # the lock file is never deleted, so no cleanup race exists


def test_concurrent_lock_holders_never_overlap(tmp_path: Path):
    lock = tmp_path / ".shared.lock"
    inside: list[int] = []
    overlaps: list[int] = []

    def work(k: int) -> None:
        for _ in range(5):
            with file_lock(lock, 30):
                if inside:
                    overlaps.append(k)
                inside.append(k)
                time.sleep(0.002)
                inside.remove(k)

    workers = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert overlaps == []


# ---- the evaluator's own commands without the optional dependencies -----------------------------


def blocking(*modules: str) -> str:
    """Python code that makes `modules` impossible to import or find, as when they are not
    installed."""
    return textwrap.dedent(f"""
        import importlib.abc, importlib.machinery, sys
        BLOCKED = {set(modules)!r}
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCKED:
                    raise ModuleNotFoundError(name)
                return None
        sys.meta_path.insert(0, Block())
        import importlib.util
        real = importlib.util.find_spec
        def find(name, *args):
            return None if name.split(".")[0] in BLOCKED else real(name, *args)
        importlib.util.find_spec = find
    """)


BLOCK = blocking("yaml", "matplotlib")


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("from evalkit.entry import main; code = main(['list-metrics'])", "evalkit needs pyyaml"),
        (
            "from evalkit.entry import tool; code = tool(['plot-metrics', '--demo'])",
            "evalkit-tool plot-metrics needs pyyaml, matplotlib",
        ),
        (
            "from interactionbench.cli import main; code = main(['metrics', 'list-metrics'])",
            "evalkit needs",
        ),
    ],
)
def test_entry_points_without_the_evaluation_extra_say_what_to_install(call: str, expected: str):
    script = BLOCK + call + "\nsys.exit(code)\n"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 2, result.stderr
    # the smallest extra with these modules: the evaluator's commands need no simulator
    assert expected in result.stderr and "interactionbench[evaluation-core]" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_tool_without_its_extra_names_the_extra(monkeypatch: pytest.MonkeyPatch, capsys):
    from evalkit import entry

    monkeypatch.setattr(
        entry, "missing", lambda modules: ["trimesh"] if "trimesh" in modules else []
    )
    assert entry.tool(["build-ib-viewer3d", "--manifest", "m.json", "--out", "o"]) == 2
    assert "interactionbench[evaluation-web]" in capsys.readouterr().err


def _tool(args: list[str]) -> str:
    return f"from evalkit.entry import tool; code = tool({args!r})"


def _blocked_run(modules: tuple[str, ...], call: str, cwd: Path) -> subprocess.CompletedProcess:
    script = blocking(*modules) + call + "\nsys.exit(code)\n"
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=cwd
    )


SIMULATION_AND_WEB = ("mujoco", "trimesh", "scipy")


def test_serving_a_built_page_needs_no_simulator_or_web_build_tools(tmp_path: Path):
    """`ib-demo serve` (an already built page) runs without MuJoCo, trimesh and SciPy: its help,
    and the launcher's own refusal of a folder that is no built page (exit through its own check,
    not through a dependency guard)."""
    help_ = _blocked_run(SIMULATION_AND_WEB, _tool(["ib-demo", "serve", "--help"]), tmp_path)
    assert help_.returncode == 0 and "--site" in help_.stdout, help_.stderr
    served = _blocked_run(
        SIMULATION_AND_WEB,
        "from evalkit.entry import tool\ntry:\n    code = tool(['ib-demo', 'serve', '--site', "
        "'no page here', '--port', '0'])\nexcept SystemExit as e:\n    print(e.code); code = 3\n",
        tmp_path,
    )
    assert served.returncode == 3 and "no index.html" in served.stdout, served.stderr
    assert "mujoco" not in served.stderr and "trimesh" not in served.stderr


def test_serving_names_its_own_small_extra(tmp_path: Path):
    blocked = _blocked_run(("yaml",), _tool(["ib-demo", "serve", "--site", "x"]), tmp_path)
    assert blocked.returncode == 2 and "interactionbench[evaluation-core]" in blocked.stderr
    assert "pyyaml" in blocked.stderr and "mujoco" not in blocked.stderr


def test_the_launcher_check_runs_its_own_complete_checks_without_extras(tmp_path: Path):
    """`ib-demo check` is never cut short by the entry guard: it runs every check and lists
    every missing module itself (exit 1, nothing written)."""
    done = _blocked_run(
        SIMULATION_AND_WEB,
        "from evalkit.entry import tool; code = tool(['ib-demo', 'check', '--manifest', "
        "'missing dir/manifest.json', '--work', 'work dir', '--godot', 'no godot', "
        "'--web-template', 'none.zip'])",
        tmp_path,
    )
    assert done.returncode == 1, done.stderr
    assert "[FAIL]" in done.stdout and "mujoco" in done.stdout and "trimesh" in done.stdout
    assert "manifest" in done.stdout.lower() and not (tmp_path / "work dir").exists()


def test_help_print_path_and_patch_checks_need_no_extra(tmp_path: Path):
    everything = ("yaml", "matplotlib", "mujoco", "trimesh", "scipy", "PIL", "imageio_ffmpeg")
    usage = _blocked_run(
        everything, "from evalkit.entry import tool; code = tool(['--help'])", tmp_path
    )
    assert usage.returncode == 0 and "make-composites" in usage.stdout, usage.stderr
    where = _blocked_run(everything, _tool(["--print-path", "build_ib_demo.sh"]), tmp_path)
    assert where.returncode == 0 and Path(where.stdout.strip()).is_file(), where.stderr
    patch = _blocked_run(
        everything, "from evalkit.entry import tool; code = tool(['ib-godot', '--help'])", tmp_path
    )
    assert patch.returncode in (0, 2) and "Traceback" not in patch.stderr
    assert "needs" not in patch.stderr and "interactionbench[" not in patch.stderr


def test_video_composites_need_only_the_video_extra(tmp_path: Path):
    """make-composites runs with Pillow and imageio-ffmpeg alone (its labels fall back from
    matplotlib's font), as `interactionbench[evaluation-video]` installs them."""
    pytest.importorskip("PIL")
    pytest.importorskip("imageio_ffmpeg")
    renders = _renders(tmp_path, "7", ("a_kin", "b_kin"))
    call = _tool(
        ["make-composites", "--renders", str(renders), "--out", str(tmp_path / "out")]
        + ["--composite", "pair=7:2:a_kin,b_kin"]
    )
    done = _blocked_run(("yaml", "matplotlib", "mujoco", "trimesh", "scipy"), call, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    made = tmp_path / "out" / "pair.mp4"
    assert made.read_bytes()[4:8] == b"ftyp"
    assert json.loads(made.with_suffix(".panels.json").read_text())["n_panels"] == 2
    no_video = _blocked_run(("PIL",), call, tmp_path)
    assert no_video.returncode == 2 and "interactionbench[evaluation-video]" in no_video.stderr


def _renders(root: Path, clip: str, names: tuple[str, ...]) -> Path:
    import imageio_ffmpeg

    renders = root / "renders"
    for name in names:
        video = renders / clip / name / "video.mp4"
        video.parent.mkdir(parents=True)
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
             "testsrc=size=160x90:rate=30:duration=0.5", "-pix_fmt", "yuv420p", str(video)],
            check=True, capture_output=True, timeout=120,
        )  # fmt: skip
    return renders


def test_an_explicit_composite_that_is_not_made_fails(tmp_path: Path, monkeypatch, capsys):
    """A composite asked for with --composite is an error when a panel is missing, when ffmpeg
    fails or writes no MP4, and when its layout is impossible; the demo batch only skips."""
    pytest.importorskip("PIL")
    pytest.importorskip("imageio_ffmpeg")
    from evalkit.tools import make_composites2 as mc

    renders = _renders(tmp_path, "7", ("a_kin", "b_kin", "c_kin"))
    out = tmp_path / "out"
    base = ["--renders", str(renders), "--out", str(out)]
    assert mc.main([*base, "--composite", "gone=7:2:a_kin,absent_kin"]) == 1
    assert "absent_kin" in capsys.readouterr().err and not (out / "gone.mp4").exists()
    # three panels in two columns: a grid with one empty cell, really written
    assert mc.main([*base, "--composite", "three=7:2:a_kin,b_kin,c_kin"]) == 0
    assert mc.is_mp4(out / "three.mp4")
    for bad in ("x=7:3:a_kin,b_kin", "x=7:0:a_kin", "x=../7:1:a_kin", "x=7:1:a_kin,a_kin"):
        with pytest.raises(SystemExit):
            mc.main([*base, "--composite", bad])
    monkeypatch.setattr(mc, "FF", str(tmp_path / "no ffmpeg here"))
    assert mc.main([*base, "--composite", "broken=7:2:a_kin,b_kin"]) == 1
    assert "FAILED broken.mp4" in capsys.readouterr().err
    fake = tmp_path / "ffmpeg without output.py"
    fake.write_text("import sys\nsys.exit(0)\n")
    # A real process, on every OS, that exits successfully without making an MP4.
    # A .cmd shim would reparse ffmpeg's filter-graph pipes as shell commands.
    monkeypatch.setattr(mc, "FF", [sys.executable, str(fake)])
    assert mc.main([*base, "--composite", "silent=7:2:a_kin,b_kin"]) == 1
    assert "wrote no MP4" in capsys.readouterr().err
    # the inherited batch (no --composite) still skips the demo examples it cannot make
    assert mc.main(base) == 0 and "SKIP hug_1137_all4.mp4" in capsys.readouterr().out


def test_render_demo_frames_does_not_force_egl_outside_headless_linux():
    script = (
        "import os, sys\nos.environ.pop('MUJOCO_GL', None)\n"
        "import evalkit.tools.render_demo_frames\n"
        "print(os.environ.get('MUJOCO_GL'))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    expected = "egl" if sys.platform.startswith("linux") and not env.get("DISPLAY") else "None"
    assert result.stdout.strip() == expected


CLI = "import sys; from interactionbench.cli import main; sys.exit(main())"


def _cli(args: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", CLI, *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=300,
    )


# MuJoCo refuses an unknown MUJOCO_GL everywhere; `egl` does not exist on macOS and Windows.
INVALID_BACKENDS = ["not-a-backend", *([] if sys.platform.startswith("linux") else ["egl"])]


@pytest.mark.parametrize("backend", INVALID_BACKENDS)
def test_evaluation_preflight_reports_an_unusable_backend_without_a_traceback(
    trial: dict[str, Path], tmp_path: Path, backend: str
):
    """`evaluate`, `run --evaluate` and `results --evaluation-config` in a fresh process with an
    explicit MUJOCO_GL this platform cannot use: a typed message naming the value and what to
    use instead, exit status 2, and the user's setting is reported, never replaced."""
    env = {**os.environ, "MUJOCO_GL": backend}
    env.pop("PYOPENGL_PLATFORM", None)
    config = trial["config"]
    commands = [
        ["evaluate", str(tmp_path / "missing outcome"), "--config", str(config)],
        ["run", str(trial["setup"]), "--run-id", "never", "--evaluate",
         "--evaluation-config", str(config)],
        ["results", "--runs", str(tmp_path), "--port", "0", "--state", str(tmp_path / "state"),
         "--evaluation-config", str(config)],
    ]  # fmt: skip
    for args in commands:
        done = _cli(args, env, tmp_path)
        assert done.returncode == 2, (args, done.stdout, done.stderr)
        assert "Traceback" not in done.stderr, done.stderr
        assert f"MUJOCO_GL is {backend!r}" in done.stderr, done.stderr
        assert "MuJoCo is installed but cannot start here" in done.stderr
        assert "MUJOCO_GL is used exactly as set" in done.stderr
    assert not (trial["runs"] / "never").exists()  # the trial never started
    assert not (tmp_path / "state").exists()


def test_evaluation_preflight_reports_a_native_library_that_does_not_load(
    trial: dict[str, Path], tmp_path: Path
):
    """A MuJoCo whose native library fails to initialise (as a missing DLL does on Windows) is a
    typed, actionable error too, not a traceback and not 'install the extra'."""
    fake = tmp_path / "fake site" / "mujoco"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(
        "raise ImportError('DLL load failed while importing _functions: The specified module "
        "could not be found.')\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(fake.parent), *filter(None, [
        os.environ.get("PYTHONPATH")])])}  # fmt: skip
    env.pop("MUJOCO_GL", None)
    done = _cli(
        ["evaluate", str(tmp_path / "missing outcome"), "--config", str(trial["config"])],
        env,
        tmp_path,
    )
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert "ImportError: DLL load failed while importing _functions" in done.stderr
    assert "reinstall interactionbench[evaluation]" in done.stderr
    from interactionbench.evaluation import EvaluationBackendError, EvaluationUnavailable

    assert issubclass(EvaluationBackendError, EvaluationUnavailable)


def test_the_packaged_example_configs_are_valid():
    import interactionbench.evaluation as package
    from interactionbench.evaluation.engine import preflight

    examples = Path(package.__file__).parent / "examples"
    names = sorted(p.name for p in examples.glob("*.yaml"))
    assert names == ["g1-handshake.yaml", "own-scenario.yaml"]
    preflight(load_evaluation_config(examples / "g1-handshake.yaml"))
    own = load_evaluation_config(examples / "own-scenario.yaml")
    assert own.clip == "pair-03" and own.name == "my-study"
    assert own.human_import == (examples.parent / "imports" / "pair-03").resolve()
    assert own.scenario == (examples / "scenarios" / "firm-handshake.yaml").resolve()


def test_results_server_refuses_to_start_without_the_evaluator(tmp_path: Path, monkeypatch):
    from interactionbench.evaluation import errors
    from interactionbench.evaluation.server import ResultsApp

    real = errors.__import__ if hasattr(errors, "__import__") else __import__

    def missing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", missing)
    (tmp_path / "runs").mkdir()
    # showing saved evaluations needs the core only; evaluating needs the simulator too
    with pytest.raises(errors.EvaluationUnavailable, match=r"interactionbench\[evaluation-core\]"):
        ResultsApp([tmp_path / "runs"], state=tmp_path / "state")
    config = tmp_path / "config.yaml"
    config.write_text("schema: interactionbench.evaluation-config.v1\nrobot: g1_mjlab\n")
    with pytest.raises(errors.EvaluationUnavailable, match=r"interactionbench\[evaluation\]"):
        ResultsApp([tmp_path / "runs"], state=tmp_path / "state", evaluation_configs=[config])
    assert not (tmp_path / "state").exists()


TWO_GROUPS = """<mujoco>
  <asset><mesh name="tetra" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/></asset>
  <worldbody>
    <body name="left" pos="-0.5 0 1"><freejoint/><geom type="mesh" mesh="tetra" group="1"/></body>
    <body name="right" pos="0.5 0 1"><freejoint/><geom type="mesh" mesh="tetra" group="2"/></body>
  </worldbody>
</mujoco>
"""


def test_mesh_groups_belong_to_each_export_even_when_exports_run_at_once(tmp_path: Path):
    """The exporter's group is a parameter: concurrent evaluations with different
    `viewer_mesh_group` settings each export their own group (a shared module setting would let
    one evaluation export the other's group while recording its own)."""
    trimesh = pytest.importorskip("trimesh")
    from evalkit.third_party.ib_viewer import visuals

    model = tmp_path / "two groups.xml"
    model.write_text(TWO_GROUPS)
    default = visuals.GROUP
    barrier = threading.Barrier(8)
    wrong: list[tuple[int, list[str]]] = []

    def export(k: int) -> None:
        group = 1 + k % 2
        out = tmp_path / f"export {k}.glb"
        barrier.wait()
        visuals.export(model, out, group=group)
        scene = trimesh.load(out, file_type="glb")
        names = sorted(scene.graph.nodes_geometry)
        expected = "left" if group == 1 else "right"
        if not names or not all(n.startswith(f"{expected}__visual") for n in names):
            wrong.append((group, names))

    workers = [threading.Thread(target=export, args=(k,)) for k in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(120)
    assert wrong == [] and visuals.GROUP == default == 2
    # the legacy default is unchanged: group 2 when no group is given
    visuals.export(model, tmp_path / "default.glb")
    names = trimesh.load(tmp_path / "default.glb", file_type="glb").graph.nodes_geometry
    assert all(n.startswith("right__visual") for n in names)
    with pytest.raises(ValueError, match="No visual meshes in group 3 of two groups.xml"):
        visuals.export(model, tmp_path / "none.glb", group=3)
