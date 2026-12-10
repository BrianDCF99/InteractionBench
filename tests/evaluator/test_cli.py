import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT

from evalkit.cli import main, table_rows, to_jsonable
from evalkit.robot_config import find_robot_config, load_robot_config
from evalkit.runner import run_clip
from evalkit.scenarios.scenario import load_scenario
from evalkit.synthetic import ROBOT_R_WRIST, make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")


def strict_load(path):
    def no_nan(tok):
        raise ValueError(f"non-strict JSON constant {tok}")

    return json.loads(Path(path).read_text(), parse_constant=no_nan)


def test_cli_run_prints_table_and_writes_valid_json(tmp_path, capsys):
    clip = tmp_path / "synthetic.npz"
    assert main(["synth", "--out", str(clip)]) == 0
    assert (
        main(
            ["run", "--clip", str(clip), "--scenario", "handshake", "--out", str(tmp_path / "res")]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "whole_clip" in out and "in_window" in out and "f1.tau_0.35.f1" in out
    assert "scope" in out and "metric" in out and "value" in out
    path = tmp_path / "res" / "synthetic_synthetic_handshake.json"
    r = strict_load(path)
    m = r["meta"]
    for k in (
        "source",
        "robot",
        "method",
        "fps",
        "floor_height_m",
        "skating_theta_m_s",
        "contact_tolerance_cm",
        "fixed_sole_offset_m",
        "foot_height_primary",
        "f1_taus_m",
        "hand_offset_m",
        "height_ratio_robot_over_human",
        "torso_margin_m",
        "floor_snap",
    ):
        assert k in m
    assert (m["source"], m["robot"], m["method"], m["fps"]) == (
        "reference",
        "synthetic_g1",
        "synthetic",
        59.94,
    )
    assert (m["floor_height_m"], m["skating_theta_m_s"], m["contact_tolerance_cm"]) == (
        0.0,
        0.2,
        2.0,
    )
    sc = r["scenario"]
    assert (
        sc["tau_m"],
        sc["k_frames"],
        sc["margin_m"],
        sc["hysteresis"],
        sc["hold_trim_frac"],
    ) == (0.35, 5, 0.05, True, 0.2)
    assert sc["windows"] == [[40, 80]]
    for tau in ("tau_0.2", "tau_0.35", "tau_0.5"):
        for scope in ("whole_clip", "in_window"):
            f = r[scope]["f1"][tau]
            assert f["f1"] == 1.0 and "n_contact_frames" in f and "n_frames" in f
    assert (
        r["whole_clip"]["f1"]["tau_0.35"]["n_frames"] == 120
        and r["in_window"]["f1"]["tau_0.35"]["n_frames"] == 40
    )
    assert r["whole_clip"]["awd"]["awd_cross_m"] == 0.0 and "awd_full_m" in r["whole_clip"]["awd"]
    assert r["whole_clip"]["jpe"]["status"] == "skipped"
    s = r["in_window"]["success"]
    assert s["distance_std"]["std_criterion_can_fail"] is False and "position_std" in s
    assert "NOT claimed" in s["position_std"]["note"]
    assert r["window_sensitivity"]["windows_stable"] is True
    f = r["whole_clip"]["foot_floor_penetration"]["robot1"]
    assert set(f) == {
        "headline_true_sole",
        "secondary_duration_tol0_true_sole",
        "secondary_pdf_literal_link_origin",
    }
    assert (
        "frac_deeper_than_1cm" in f["headline_true_sole"]
        and "median_depth_cm" in f["headline_true_sole"]
    )
    assert m["fixed_sole_offset_m"] is None and m["foot_height_primary"] == "true per-frame sole z"


def test_cli_cli_flags_are_recorded(tmp_path, capsys):
    clip = tmp_path / "c.npz"
    main(["synth", "--out", str(clip)])
    main(
        [
            "run",
            "--clip",
            str(clip),
            "--scenario",
            "reach",
            "--out",
            str(tmp_path),
            "--floor-height",
            "0.02",
            "--theta",
            "0.1",
            "--tolerance-cm",
            "3",
        ]
    )
    r = strict_load(tmp_path / "synthetic_synthetic_reach.json")
    assert (
        r["meta"]["floor_height_m"],
        r["meta"]["skating_theta_m_s"],
        r["meta"]["contact_tolerance_cm"],
    ) == (0.02, 0.1, 3.0)
    assert (
        r["whole_clip"]["foot_skating"]["robot1"]["primary_pdf_definition"]["skating_theta_m_s"]
        == 0.1
    )
    assert r["whole_clip"]["reach_sanity"]["pass"] is False  # the synthetic wrists do meet
    assert (
        r["whole_clip"]["f1"]["tau_0.35"]["n_contact_frames"] == 40
    )  # reach pairs measured on the human too


def test_every_builtin_scenario_runs_on_a_synthetic_clip():
    clip = make_clip()
    for name in ("handshake", "hug", "dance", "reach"):
        r = run_clip(clip, load_scenario(name), CFG)
        assert r["meta"]["scenario"] == name and "whole_clip" in r and "in_window" in r
    assert "untuned" in run_clip(clip, load_scenario("dance"), CFG)["warnings"][0]
    assert run_clip(make_clip(contact_frames=(0, 0)), load_scenario("handshake"), CFG)[
        "in_window"
    ] == {"status": "no_contact_window"}


def test_nan_becomes_null_and_numpy_is_serialised():
    out = to_jsonable({"a": float("nan"), "b": np.float64(1.5), "c": np.arange(2), "d": (1, 2)})
    assert out == {"a": None, "b": 1.5, "c": [0, 1], "d": [1, 2]}
    json.dumps(out, allow_nan=False)


def hug_clip(x_inside, z_inside=1.125):
    """Agent 1's right wrist (human and robot) is at (x_inside, 0, z_inside) during frames
    30..70."""
    c = make_clip(T=100, contact_frames=(0, 0))
    p_h, p_r = c.pos_h1.copy(), c.pos_r1.copy()
    for arr, idx in ((p_h, 21), (p_r, ROBOT_R_WRIST)):
        arr[:, idx, 0], arr[:, idx, 1], arr[:, idx, 2] = -0.6, 0.0, 1.125
        arr[30:70, idx, 0], arr[30:70, idx, 2] = x_inside, z_inside
    return dataclasses.replace(c, pos_h1=p_h, pos_r1=p_r)


def test_hug_reports_both_torso_distance_definitions_side_by_side():
    r = run_clip(
        hug_clip(0.4), load_scenario("hug"), CFG
    )  # 0.1 m from the box surface, 0.2 m from its centre
    assert r["scenario"]["windows"] == [[30, 70]]
    s = r["in_window"]["success"]
    assert s["box_surface"]["success"] and s["torso_center"]["success"]
    assert "unverified" in s["note"]
    g, gc = r["in_window"]["hand_gap"], r["in_window"]["hand_gap_torso_center"]
    assert g["in_window"]["robot_mean_m"] == pytest.approx(0.1) and gc["in_window"][
        "robot_mean_m"
    ] == pytest.approx(0.2)
    assert r["in_window"]["wrist_in_torso"]["robot"]["share_any_wrist"] == 0.0
    inside = run_clip(hug_clip(0.6), load_scenario("hug"), CFG)
    assert inside["in_window"]["wrist_in_torso"]["robot"]["share_any_wrist"] == 1.0
    assert inside["in_window"]["wrist_in_torso"]["human_baseline"]["share_any_wrist"] == 1.0
    assert not any("wrist_in_torso" in str(k) for k in inside["whole_clip"])  # in-window only


def test_hug_center_distance_can_disagree_with_surface():
    # 0.28 m above the box top (z = 1.35): surface distance 0.28 m (< 0.45), centre distance ~0.505
    # m (> 0.45)
    r = run_clip(hug_clip(0.6, 1.63), load_scenario("hug"), CFG)
    s = r["in_window"]["success"]
    assert s["box_surface"]["success"] is True and s["torso_center"]["success"] is False
    assert r["in_window"]["hand_gap_torso_center"]["in_window"]["robot_mean_m"] == pytest.approx(
        0.505, abs=1e-3
    )


def test_scope_follows_the_scenario_metric_list():
    r = run_clip(make_clip(), load_scenario("reach"), CFG)
    assert "awd" not in r["whole_clip"] and "foot_skating" in r["whole_clip"]
    assert r["in_window"] == {"status": "no_contact_window"}  # reach has no windows


def test_table_rows_are_labelled_by_scope():
    r = run_clip(make_clip(), load_scenario("handshake"), CFG)
    rows = table_rows(r)
    assert {s for s, _, _ in rows} <= {"whole_clip", "in_window", "window_sensitivity"}
    assert any(s == "in_window" and k.startswith("hand_gap") for s, k, _ in rows)


def test_find_robot_config_by_robot_name_and_missing():
    assert find_robot_config("synthetic_g1", [ROOT / "configs" / "robots"]).foot_links == (
        "left_ankle",
        "right_ankle",
    )
    g1 = find_robot_config("g1", [ROOT / "configs" / "robots"])
    assert g1.foot_sole_offset_m is None and g1.hand_offset_m["left_wrist"] == (0.0, 0.0, 0.0)
    with pytest.raises(FileNotFoundError):
        find_robot_config("nope", [ROOT / "configs" / "robots"])


def test_python_dash_m_entry_point_runs(tmp_path):
    clip = tmp_path / "c.npz"
    subprocess.run(
        [sys.executable, "-m", "evalkit", "synth", "--out", str(clip)],
        check=True,
        capture_output=True,
    )
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "evalkit",
            "run",
            "--clip",
            str(clip),
            "--scenario",
            "hug",
            "--out",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert "scenario hug" in p.stdout
