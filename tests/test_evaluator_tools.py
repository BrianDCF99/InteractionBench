"""The evaluator's tools, run through the installed interfaces (`evalkit-tool NAME`) on synthetic
data only: metric charts from a long-format CSV, labelled video composites from generated videos,
rendered replay frames from a converted synthetic clip, and the InteractionBench data build from a
runs manifest of real synthetic trials."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")

from evalkit.entry import tool  # noqa: E402
from evalkit.tools.__main__ import SCRIPTS, TOOLS  # noqa: E402


def test_every_tool_is_reachable_through_the_installed_dispatcher(capsys):
    assert tool(["--help"]) == 0
    listed = capsys.readouterr().out
    for name in TOOLS:
        assert name in listed
    for script in SCRIPTS:
        assert tool(["--print-path", script]) == 0
        path = Path(capsys.readouterr().out.strip())
        assert path.is_file() and path.name == script
        bash = shutil.which("bash")
        if bash:
            assert subprocess.run([bash, "-n", path.as_posix()]).returncode == 0
    assert tool(["no-such-tool"]) == 2
    assert tool(["--print-path", "nope.sh"]) == 2


def test_plot_metrics_draws_charts_from_a_long_csv(tmp_path: Path, capsys):
    rows = ["clip,variant,stage,metric,value,unit,better,degenerate,source"]
    for clip in ("c1", "c2"):
        for variant, offset in (("gmr", 0.0), ("omni", 1.5)):
            rows.append(
                f"{clip},{variant},kinematic,hand_gap_cm,{10 + offset},cm,lower,0,synthetic"
            )
            rows.append(f"{clip},{variant},kinematic,pen_max_cm,{2 + offset},cm,lower,0,synthetic")
            rows.append(f"{clip},{variant},pd_pinned_root,hand_gap_cm,{12 + offset},cm,lower,0,s")
    data = tmp_path / "long metrics.csv"
    data.write_text("\n".join(rows) + "\n")
    out = tmp_path / "charts out"
    assert tool(["plot-metrics", str(data), "--out", str(out)]) == 0
    charts = sorted(p.name for p in out.glob("*.png"))
    assert charts and all((out / name).read_bytes()[:4] == b"\x89PNG" for name in charts)
    assert any("c1" in name for name in charts) and any("c2" in name for name in charts)
    demo = tmp_path / "demo charts"
    assert tool(["plot-metrics", "--demo", "--out", str(demo)]) == 0
    assert list(demo.glob("*.png"))


# A long CSV as export-long writes it: a metric that was not available for a run has a blank
# value. c1 mixes available and unavailable values; every value of c2 is unavailable.
UNAVAILABLE_ROWS = """\
clip,variant,stage,metric,value,unit,better,degenerate,source
c1,gmr,kinematic,hand_gap_wrist_rr_handshake,10.5,cm,lower,0,synthetic
c1,omni,kinematic,hand_gap_wrist_rr_handshake,8.25,cm,lower,0,synthetic
c1,gmr,kinematic,skating_max_velocity,,m/s,lower,0,synthetic
c1,omni,kinematic,skating_max_velocity,,m/s,lower,0,synthetic
c1,gmr,kinematic,sole_penetration_max_depth_cm,0.75,cm,lower,0,synthetic
c1,omni,kinematic,sole_penetration_max_depth_cm,,cm,lower,0,synthetic
c1,gmr,kinematic,awd_cross,inf,,lower,0,synthetic
c1,omni,kinematic,awd_cross,,,lower,0,synthetic
c2,gmr,kinematic,skating_max_velocity,,m/s,lower,0,synthetic
c2,omni,kinematic,foot_sliding_holosoma_style_max_speed,,m/s,lower,0,synthetic
"""


def _report(folder: Path, clip: str) -> None:
    """A report.json record with the scenario block the panels and grouped headers read."""
    folder.mkdir(parents=True)
    scenario = {
        "scenario": "handshake", "tuned": True, "windows": [[2, 8]], "tau_m": 0.35,
        "k_frames": 5, "margin_m": 0.05, "hysteresis": True,
        "contact_pairs": [["right_wrist", "right_wrist", False]],
        "success": {"type": "handshake", "dist_m": 0.3, "min_frames": 10},
    }  # fmt: skip
    record = {
        "variant": "gmr",
        "keypoint_profile": "anatomical",
        "result": {"scenario": scenario, "meta": {"fps": 30.0, "n_frames": 10}},
    }
    (folder / "report.json").write_text(json.dumps([record]))


def test_plot_metrics_marks_unavailable_values_in_every_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """Blank (unavailable) and non-finite values are never drawn, zero-filled or used for an
    axis range: their slot says "not available", a metric without any finite value is a marked
    panel, the figure counts them, and every finite value is drawn exactly. A clip without any
    finite value still gets its figure, every panel marked, and says so."""
    import math

    from evalkit.tools import plot_metrics

    data = tmp_path / "long with blanks.csv"
    data.write_text(UNAVAILABLE_ROWS)
    figures: dict[str, list] = {}
    real_save = plot_metrics.save_figure

    def keep(fig, out):
        figures[Path(out).name] = [
            {
                "texts": [t.get_text() for t in ax.texts],
                "bars": [p.get_height() for p in ax.patches],
                "ylim": ax.get_ylim(),
            }
            for ax in fig.axes
            if ax.get_title() or ax.get_xlabel()  # a metric panel (grouped names it below)
        ]
        figures[Path(out).name + ":figure"] = [t.get_text() for t in fig.texts]
        return real_save(fig, out)

    monkeypatch.setattr(plot_metrics, "save_figure", keep)
    out = tmp_path / "bars"
    assert tool(["plot-metrics", str(data), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert (out / "metrics_clip_c1.png").is_file() and (out / "metrics_clip_c2.png").is_file()
    gap, skating, sole, awd = figures["metrics_clip_c1.png"]
    assert gap["bars"] == [10.5, 8.25] and "not available" not in gap["texts"]
    assert skating["bars"] == [] and skating["texts"].count("not available") == 2
    assert "not available on this clip" in skating["texts"]
    assert sole["bars"] == [0.75] and sole["texts"].count("not available") == 1
    assert awd["bars"] == [] and "not available on this clip" in awd["texts"]  # inf and blank
    for panel in figures["metrics_clip_c1.png"]:
        assert all(math.isfinite(v) for v in panel["ylim"])
    footer = " ".join(figures["metrics_clip_c1.png:figure"])
    assert "Not available" in footer and "5 value(s) of 3 metric(s)" in footer
    # no finite value at all: the figure is written, every panel marked, and the run says so
    assert all(
        p["bars"] == [] and "not available on this clip" in p["texts"]
        for p in figures["metrics_clip_c2.png"]
    )
    assert "clip c2:" in printed and "no metric has a finite value" in printed
    assert "clip c1:" in printed and "no metric has a finite value" not in printed.split("\n")[0]
    # panels and grouped: the slot says "not available" and the values CSV keeps it blank
    reports, pd_root = tmp_path / "reports", tmp_path / "no pd runs"
    _report(reports / "c1", "c1")
    _report(reports / "c2", "c2")
    common = ["--reports-dir", str(reports)]
    panels = tmp_path / "panels"
    assert tool(["plot-metrics", str(data), "--layout", "panels", "--out", str(panels),
                 "--pd-root", str(pd_root), *common]) == 0  # fmt: skip
    rows = list(csv.DictReader((panels / "panels_clip_c1.csv").open()))
    kinematic = {(r["metric"], r["variant"]): r for r in rows if r["stage"] == "kinematic"}
    assert kinematic[("hand_gap_wrist_rr_handshake", "gmr")]["value"] == "10.5"
    assert kinematic[("sole_penetration_max_depth_cm", "gmr")]["status"] == "plotted"
    for key in (("skating_max_velocity", "gmr"), ("sole_penetration_max_depth_cm", "omni"),
                ("awd_cross", "gmr"), ("awd_cross", "omni")):  # fmt: skip
        assert kinematic[key]["status"] == "not available" and kinematic[key]["value"] == ""
    c2 = list(csv.DictReader((panels / "panels_clip_c2.csv").open()))
    assert {r["status"] for r in c2 if r["stage"] == "kinematic"} == {"not available", "not run"}
    grouped = tmp_path / "grouped"
    assert tool(["plot-metrics", str(data), "--layout", "grouped", "--kinematic-only",
                 "--out", str(grouped), *common]) == 0  # fmt: skip
    rows = list(csv.DictReader((grouped / "grouped_clip_c1.csv").open()))
    status = {(r["metric"], r["variant"]): (r["status"], r["value"]) for r in rows}
    assert status[("hand_gap_wrist_rr_handshake", "omni")] == ("plotted", "8.25")
    assert status[("sole_penetration_max_depth_cm", "omni")] == ("not available", "")
    assert status[("awd_cross", "gmr")] == ("not available", "")
    awd_panel = next(p for p in figures["grouped_clip_c1.png"] if not p["bars"])
    assert any("not available" in text for text in awd_panel["texts"])


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001 - fall back to a system ffmpeg
        found = shutil.which("ffmpeg")
        if not found:
            pytest.skip("no ffmpeg executable (install interactionbench[evaluation-video])")
        return found


def test_make_composites_joins_generated_videos_with_labels(tmp_path: Path, monkeypatch):
    pytest.importorskip("PIL")
    ffmpeg = _ffmpeg()
    renders = tmp_path / "renders with spaces"
    for name, colour in (("gmr_kin", "red"), ("omni_kin", "blue")):
        video = renders / "c1" / name / "video.mp4"
        video.parent.mkdir(parents=True)
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
             f"color=c={colour}:s=320x180:d=1:r=30", "-pix_fmt", "yuv420p", str(video)],
            check=True,
        )  # fmt: skip
    from evalkit.tools import make_composites2

    monkeypatch.setattr(make_composites2, "FF", ffmpeg)
    out = tmp_path / "composites"
    code = tool(["make-composites", "--renders", str(renders), "--out", str(out),
                 "--composite", "pair=c1:2:gmr_kin,omni_kin"])  # fmt: skip
    assert code == 0
    video = out / "pair.mp4"
    assert video.is_file() and video.stat().st_size > 1000
    side = json.loads(video.with_suffix(".panels.json").read_text())
    assert side["clip"] == "c1" and [p["name"] for p in side["panels"]] == ["gmr_kin", "omni_kin"]
    probe = subprocess.run([ffmpeg, "-i", str(video)], capture_output=True, text=True)
    assert "1280x360" in probe.stderr  # two 640x360 panels side by side


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    pytest.importorskip("mujoco")
    from evaluation_fixtures import write_trial

    from interactionbench.evaluation import evaluate
    from interactionbench.execution import run_attempt

    paths = write_trial(tmp_path_factory.mktemp("tools") / "trial dir")
    outcome, _ = run_attempt(paths["setup"], "pd")
    result = evaluate(outcome, paths["config"])
    assert result.status == "completed", result.reason
    return {**paths, "outcome": outcome, "result": result.directory}


def test_render_demo_frames_renders_any_two_robot_clip(evaluated: dict[str, Path], tmp_path: Path):
    pytest.importorskip("PIL")
    npz = next((evaluated["result"] / "common").glob("*.npz"))
    clip, method = npz.stem.rsplit("_ib_", 1)
    method = "ib_" + method
    out = tmp_path / "frames out"
    result = subprocess.run(
        [sys.executable, "-m", "evalkit.tools.render_demo_frames", "--out", str(out),
         "--model", str(evaluated["model"]), "--npz-dir", str(npz.parent),
         "--run", f"{clip}={method}"],
        capture_output=True,
        text=True,
        timeout=300,
    )  # fmt: skip
    if result.returncode != 0 and "OpenGL" in result.stderr + result.stdout:
        pytest.skip("no OpenGL context for MuJoCo off-screen rendering on this machine")
    assert result.returncode == 0, result.stderr
    index = json.loads((out / "frames.json").read_text())
    assert set(index[clip]) == {method, "human"} and index[clip][method]["n_frames"] == 31
    assert len(list((out / clip / method).glob("*.jpg"))) == 31
    overlay = json.loads((out / "overlay.json").read_text())
    assert len(overlay[clip]["human"]["wrists"]) == 31


def test_build_ib_data_converts_and_reports_from_a_runs_manifest(
    evaluated: dict[str, Path], tmp_path: Path
):
    trial = evaluated["setup"].parent
    manifest = trial / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "retargeters": ["fixture"],
                "controllers": ["pd"],
                "runs": [
                    {
                        "clip": "tool-clip",
                        "retargeter": "fixture",
                        "import": "imports/handshake",
                        "model": "models/mini/mini.xml",
                        "outcomes": ["runs/pd"],
                    }
                ],
            }
        )
    )
    work = tmp_path / "work dir"
    code = tool(
        ["build-ib-data", "--manifest", str(manifest), "--work", str(work),
         "--robot-config", str(evaluated["robot"]), "--scenario", "handshake"]
    )  # fmt: skip
    assert code == 0
    assert (work / "common" / "tool-clip_ib_fixture.npz").is_file()
    report = json.loads((work / "reports" / "tool-clip" / "report.json").read_text())
    assert report[0]["variant"] == "ib_fixture" and "pd" in report[0]["result"]["physics_ib"]
