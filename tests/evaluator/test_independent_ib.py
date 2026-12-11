"""The independent recomputation (tests/independent_ib.py) against evalkit's physics report, and
the fall rules A (InteractionBench's) and C (the PDF's).

Small made-up fixtures run everywhere. The eight real runs are checked only when the local run
folder exists (IB_RUNS, a required setting: the folder that holds manifest.json, the run folders
and reports/<clip>/report.json;
manifest.json, the outcome folders it lists and reports/<clip>/report.json); otherwise those tests
skip. No motion data is read into or written to git.
"""

import json
import os
import sqlite3
from pathlib import Path

import independent_ib as X
import numpy as np
import pytest
import yaml
from evaluator_paths import PKG
from test_adapters import CFG
from test_ib_adapter import MODEL, resync, write_fixture
from test_ib_physics import FALL_S, kin_result, write_outcome

from evalkit import ib_physics as IP
from evalkit.adapters.ib import convert_reference
from evalkit.scenarios.scenario import load_scenario

ROOT = PKG
IB_RUNS = Path(os.environ.get("IB_RUNS", "IB_RUNS-is-not-set")).expanduser()


# ----------------------------------------------------------------------------------------------
# the independent functions, by hand
def test_rule_a_by_hand():
    t = np.arange(0, 1, 0.005)
    z = np.full(len(t), 0.9)
    z[(t >= 0.3) & (t < 0.45)] = 0.1
    assert X.rule_a(t, z, 0.005) is None  # 30 states: 0.145 + 0.005 = 0.15 s < 0.2 s
    z[(t >= 0.6) & (t < 0.8)] = 0.1  # 40 states: 0.195 + 0.005 = 0.2 s: exactly long enough
    assert X.rule_a(t, z, 0.005) == pytest.approx(0.6)
    z[(t >= 0.6) & (t < 0.795)] = 0.1
    z[(t >= 0.795) & (t < 0.8)] = 0.9  # 39 states: 0.19 + 0.005 = 0.195 s: not a fall
    assert X.rule_a(t, z, 0.005) is None
    z2 = np.full(len(t), 0.9)
    z2[:] = 0.449
    assert (
        X.rule_a(t, z2, 0.005) == 0.0
    )  # below the line from the first state: the stretch starts at 0
    z3 = np.full(len(t), 0.9)
    z3[(t >= 0.2) & (t < 1)] = 0.45
    assert X.rule_a(t, z3, 0.005) is None  # exactly 0.45 m is not below it


def test_hand_gap_by_hand():
    p1 = {
        "left": np.array([[0, 0, 0], [0, 0, 0]], float),
        "right": np.array([[1, 0, 0], [1, 0, 0]], float),
    }
    p2 = {
        "left": np.array([[1, 0, 0.3], [5, 0, 0]], float),
        "right": np.array([[1, 0, 0.5], [1, 3, 4]], float),
    }
    np.testing.assert_allclose(
        X.wrist_gap_cm(p1, p2, "handshake"), [50.0, 500.0]
    )  # right-right only
    np.testing.assert_allclose(
        X.wrist_gap_cm(p1, p2, "hug"), [30.0, 400.0]
    )  # frame 0: min(|(1,0,.3)|, |(1,0,.5)|, |(0,0,.3)-...|...)
    assert X.window_mean(np.arange(10.0), [(2, 4), (8, 10)]) == pytest.approx(np.mean([2, 3, 8, 9]))
    assert (
        X.first_fall_frame([None, 0.1], 29.97) == 3
        and X.first_fall_frame([None, None], 29.97) is None
    )  # ceil(0.1 x 29.97 = 2.997)
    assert X.mpjpe(np.zeros((2, 3, 3)), np.tile([0.6, 0.0, 0.8], (2, 3, 1))) == pytest.approx(1.0)


def test_kept_frames_from_native_counts():
    for native, kept in ((283, 142), (282, 141), (284, 142)):
        t = np.arange(native) * 16_683_350
        idx, ts, fps = X.kept(t)
        assert (
            len(idx) == kept
            and idx[-1] == 2 * (kept - 1)
            and fps == pytest.approx(29.97, abs=1e-3)
            and ts[1] == pytest.approx(2 * 16_683_350 / 1e9)
        )


# ----------------------------------------------------------------------------------------------
# against evalkit on a fixture
def run_fixture(tmp_path, **kw):
    d = write_fixture(tmp_path)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    out = write_outcome(tmp_path / "outcome", d, **kw)
    return d, clip, out


def test_independent_numbers_equal_the_report_on_a_fixture(tmp_path):
    d, clip, out = run_fixture(tmp_path)
    b = IP.physics_block(clip, out, d / MODEL, CFG, load_scenario("handshake"), kin_result())
    r = X.recompute(out, d / MODEL, "handshake", [(2, 11)])
    hg = b["interaction"]["hand_gap_cm"]
    assert r["n_frames"] == clip.n_frames == 11 and r["fps"] == pytest.approx(clip.fps)
    assert r["gap_ref_cm"] == pytest.approx(
        hg["kinematic_reference_window_mean"], rel=1e-9, abs=1e-9
    )
    assert r["gap_sim_cm"] == pytest.approx(hg["physics_window_mean"], rel=1e-9, abs=1e-9)
    assert (
        r["fall_s"][0]
        == pytest.approx(b["fall"]["robot1"]["time_s"], abs=1e-12)
        == pytest.approx(FALL_S)
        and r["fall_s"][1] is None
        and b["fall"]["robot2"]["time_s"] is None
    )
    assert r["first_fall_frame"] == b["fall"]["first_fall_frame"] == 3
    for i in (0, 1):
        assert r["mpjpe_m"][i] == pytest.approx(
            b["tracking"]["all_frames"][f"robot{i + 1}"]["mpjpe_m"], rel=1e-9, abs=1e-9
        )
    assert (
        r["mpjpe_m"][0] > 0.1 > r["mpjpe_m"][1]
    )  # robot 1 fell (pelvis 0.9 -> 0.1 m), robot 2 follows its reference


def test_independent_hug_gap_is_the_closest_of_four_pairs(tmp_path):
    d, clip, out = run_fixture(tmp_path)
    b = IP.physics_block(clip, out, d / MODEL, CFG, load_scenario("hug"), kin_result())
    r = X.recompute(out, d / MODEL, "hug", [(2, 11)])
    assert r["gap_ref_cm"] == pytest.approx(
        b["interaction"]["hand_gap_cm"]["kinematic_reference_window_mean"], rel=1e-9
    )
    assert r["gap_sim_cm"] == pytest.approx(
        b["interaction"]["hand_gap_cm"]["physics_window_mean"], rel=1e-9
    )


# ----------------------------------------------------------------------------------------------
# rule A against rule C
def set_pelvis_z(run_dir, z_of_t, actor="person1"):
    """Rewrite one actor's pelvis height (configuration z and the pelvis body pose) in every
    sampled state of an outcome's database."""
    con = sqlite3.connect(run_dir / "run.sqlite3")
    for tick, raw in con.execute("select tick, state from step where state is not null").fetchall():
        s = json.loads(raw)
        z = z_of_t(s["time_s"])
        s["actors"][actor]["configuration"][2] = z
        s["actors"][actor]["body_poses"]["pelvis"][2] = z
        con.execute("update step set state = ? where tick = ?", (json.dumps(s), tick))
    con.commit()
    con.close()


def lowered_reference(tmp_path, z):
    """A fixture whose robot 1 reference stands with its pelvis at height z the whole time (the
    reference file edited, identities recorded again)."""
    d = write_fixture(tmp_path)
    ref = json.loads((d / "reference.json").read_text())
    for row in ref["actors"]["person1"]["qpos"]:
        row[2] = z
    (d / "reference.json").write_text(json.dumps(ref))
    resync(d)
    return d


def fall_block(d, out):
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    return IP.physics_block(clip, out, d / MODEL, CFG, load_scenario("handshake"), kin_result())[
        "fall"
    ]["robot1"]


def test_a_fall_by_rule_a_that_is_not_one_by_rule_c(tmp_path):
    """The reference crouches to 0.40 m and the robot tracks it exactly: pelvis below 0.45 m for
    the whole run (rule A: fall), zero height and
    rotation error (rule C: no fall)."""
    d = lowered_reference(tmp_path, 0.40)
    out = write_outcome(tmp_path / "outcome", d, fall_s=99.0)
    set_pelvis_z(out, lambda t: 0.40)
    f = fall_block(d, out)
    assert (
        f["fell"] is True
        and f["time_s"] == pytest.approx(0.0)
        and "0.45 m" in f["rule"]
        and "0.2 s" in f["rule"]
    )
    assert (
        f["pdf_rule_first_frame"] is None
        and f["pdf_rule_time_s"] is None
        and "0.25 m" in f["pdf_rule"]
        and "0.8 rad" in f["pdf_rule"]
    )
    ind = X.rule_a(np.array([0.0, 0.005 * 40]), np.array([0.40, 0.40]), 0.005)
    assert ind == 0.0


def test_a_fall_by_rule_c_that_is_not_one_by_rule_a(tmp_path):
    """The robot stands at 0.60 m while its reference stands at 0.90 m: the pelvis never goes
    below 0.45 m (rule A: no fall) but is 0.30 m off
    the reference (rule C: fall)."""
    d = write_fixture(tmp_path)
    out = write_outcome(tmp_path / "outcome", d, fall_s=99.0)
    set_pelvis_z(out, lambda t: 0.60)
    f = fall_block(d, out)
    assert f["fell"] is False and f["time_s"] is None and "0.45 m" in f["rule"]
    assert (
        f["pdf_rule_first_frame"] == 0 and f["pdf_rule_time_s"] == 0.0 and "0.25 m" in f["pdf_rule"]
    )
    assert f["lowest_pelvis_m"] == pytest.approx(0.60)


def test_the_headline_first_fall_follows_rule_a_only(tmp_path):
    d = write_fixture(tmp_path)
    out = write_outcome(tmp_path / "outcome", d, fall_s=99.0)
    set_pelvis_z(out, lambda t: 0.60)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    fall = IP.physics_block(clip, out, d / MODEL, CFG, load_scenario("handshake"), kin_result())[
        "fall"
    ]
    assert (
        fall["first_fall_time_s"] is None
        and fall["first_fall_frame"] is None
        and fall["robot1"]["pdf_rule_first_frame"] == 0
    )


# ----------------------------------------------------------------------------------------------
# the eight real runs (local data only)
def _real_runs():
    """The local runs as pytest params, or [] when the folder, its manifest, a report or an
    outcome is missing or unreadable (the tests then skip)."""
    try:
        doc = json.loads((IB_RUNS / "manifest.json").read_text())
        runs = []
        for r in doc["runs"]:
            rep = json.loads((IB_RUNS / "reports" / str(r["clip"]) / "report.json").read_text())
            rec = next(
                x
                for x in rep
                if x["variant"] == f"ib_{r['retargeter']}" and x["keypoint_profile"] == "anatomical"
            )
            for o in r["outcomes"]:
                if (
                    not (IB_RUNS / o / "run.sqlite3").is_file()
                    or not (IB_RUNS / r["model"]).is_file()
                ):
                    return []
                runs.append(
                    pytest.param(
                        (r, (IB_RUNS / o).resolve(), (IB_RUNS / r["model"]).resolve(), rec),
                        id=f"{r['clip']}-{r['retargeter']}-{Path(o).name}",
                    )
                )
        return runs
    except (OSError, ValueError, KeyError, StopIteration):
        return []


REAL = _real_runs()


def _controller(outcome):
    con = sqlite3.connect(
        f"file:{(outcome / 'run.sqlite3').as_posix()}?mode=ro&immutable=1", uri=True
    )
    try:
        return json.loads(con.execute("select manifest from run").fetchone()[0])["setup"][
            "controller"
        ]["name"]
    finally:
        con.close()


@pytest.fixture(scope="module")
def emit_links():
    return yaml.safe_load((ROOT / "configs" / "robots" / "g1_mjlab.yaml").read_text())["emit_links"]


@pytest.mark.parametrize("run", REAL or [pytest.param(None, id="no-local-runs")])
@pytest.mark.external_assets
def test_real_run_hand_gap_fall_and_mpjpe_recomputed_independently(run, emit_links):
    if run is None:
        pytest.skip(
            f"no local runs under {IB_RUNS} (set IB_RUNS to the folder holding manifest.json, outcomes and reports)"  # noqa: E501 (retained literal/expectation)
        )
    pytest.importorskip("mujoco")
    r, outcome, model, rec = run
    res = rec["result"]
    b = res["physics_ib"][_controller(outcome)]
    x = X.recompute(
        outcome,
        model,
        res["scenario"]["scenario"],
        [tuple(w) for w in res["scenario"]["windows"]],
        emit_links,
    )
    hg = b["interaction"]["hand_gap_cm"]
    assert x["n_frames"] == res["meta"]["n_frames"] and x["fps"] == pytest.approx(
        res["meta"]["fps"], rel=1e-9
    )
    assert x["gap_ref_cm"] == pytest.approx(
        hg["kinematic_reference_window_mean"], rel=1e-7, abs=1e-7
    )
    assert x["gap_sim_cm"] == pytest.approx(hg["physics_window_mean"], rel=1e-7, abs=1e-7)
    if "gap_sim_from_body_poses_cm" in x:  # the raw world poses stored by the simulator, no FK
        assert x["gap_sim_from_body_poses_cm"] == pytest.approx(
            hg["physics_window_mean"], rel=1e-5, abs=1e-4
        )
    for i in (0, 1):
        assert x["fall_s"][i] == b["fall"][f"robot{i + 1}"]["time_s"]
        assert x["mpjpe_m"][i] == pytest.approx(
            b["tracking"]["all_frames"][f"robot{i + 1}"]["mpjpe_m"], rel=1e-7, abs=1e-9
        )
    assert (
        x["first_fall_s"] == b["fall"]["first_fall_time_s"]
        and x["first_fall_frame"] == b["fall"]["first_fall_frame"]
    )


@pytest.mark.parametrize("run", REAL or [pytest.param(None, id="no-local-runs")])
@pytest.mark.external_assets
def test_real_run_rule_a_from_the_database_alone(run):
    """Rule A straight from the stored pelvis heights, with no frame alignment and none of
    evalkit's code: the same fall time as the report."""
    if run is None:
        pytest.skip(f"no local runs under {IB_RUNS}")
    r, outcome, model, rec = run
    b = rec["result"]["physics_ib"][_controller(outcome)]
    ids = sorted(json.loads((outcome / "reference.json").read_text())["actors"])
    st = X.read_states(outcome, ids)
    for i, a in enumerate(ids):
        t = X.rule_a(st["time_s"], st["pelvis_z"][a], st["dt_s"])
        assert t == b["fall"][f"robot{i + 1}"]["time_s"], (a, t)
        assert (t is not None) == b["fall"][f"robot{i + 1}"]["fell"]
        if t is not None:
            assert (
                st["pelvis_z"][a][np.searchsorted(st["time_s"], t)] < X.FALL_Z_M
            )  # the stretch really starts below the line
            assert not (
                np.searchsorted(st["time_s"], t) > 0
                and st["pelvis_z"][a][np.searchsorted(st["time_s"], t) - 1] < X.FALL_Z_M
            )  # and starts there
