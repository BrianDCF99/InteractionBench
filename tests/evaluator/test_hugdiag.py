import dataclasses
import math
import re

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT

from evalkit.hugdiag import (
    HAND_PAIRS,
    hand_gap_block,
    hand_to_hand_min,
    penetration_detail,
    trigger_sweep,
    wrist_pair_distances,
)
from evalkit.keypoints import human_keypoints
from evalkit.metrics.counts import confusion_counts, prf
from evalkit.report import (
    comparison_tables,
    hug_diagnostics_text,
    pdf_wrist_text,
    penetration_text,
    run_report,
    summary_table,
    warnings_text,
)
from evalkit.robot_config import load_robot_config
from evalkit.scenarios.scenario import load_scenario, window_sensitivity
from evalkit.synthetic import ROBOT_LINKS, make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
HUG, HS = load_scenario("hug"), load_scenario("handshake")


def swap_agent2_wrists(clip):
    """Agent 2's left and right wrists trade places (human joints 20/21 and the robot wrist links),
    so the moving hand
    of agent 2 is its LEFT: agent1.right meets agent2.left (the crossed pair), LL and RR never
    touch."""
    h2 = clip.pos_h2.copy()
    h2[:, [20, 21]] = h2[:, [21, 20]]
    r2 = clip.pos_r2.copy()
    i, j = ROBOT_LINKS.index("left_wrist"), ROBOT_LINKS.index("right_wrist")
    r2[:, [i, j]] = r2[:, [j, i]]
    return dataclasses.replace(clip, pos_h2=h2, pos_r2=r2)


# ---------------- degenerate F1 ----------------
def test_prf_flags_degenerate_when_no_or_all_frames_are_contact_frames():
    allc = prf(confusion_counts(np.ones(10, bool), np.ones(10, bool)))
    none = prf(confusion_counts(np.zeros(10, bool), np.ones(10, bool)))
    some = prf(confusion_counts(np.arange(10) < 4, np.arange(10) < 4))
    assert (
        allc["degenerate"] and allc["f1"] == 1.0 and none["degenerate"] and math.isnan(none["f1"])
    )
    assert not some["degenerate"] and some["f1"] == 1.0


def test_report_prints_degenerate_instead_of_a_number_and_warns():
    clips = [
        make_clip(method="always", clip_id="c", near=0.1, far=0.1, robot_gap=(1.2, 1.2, (0, 0)))
    ]  # human touches in every frame
    runs = run_report(clips, HS, CFG)
    f = runs[0].result["whole_clip"]["f1"]["tau_0.35"]
    assert f["degenerate"] and f["n_contact_frames"] == f["n_frames"] == 120
    t = summary_table(runs) + comparison_tables(runs)
    assert "degenerate (n=120/120)" in t and "1.000 (n=120/120)" not in t
    assert any(w.startswith("DEGENERATE F1 at whole_clip.f1:") for w in runs[0].result["warnings"])
    assert "DEGENERATE F1" in warnings_text(runs)


def test_no_contact_frames_is_also_degenerate():
    runs = run_report([make_clip(method="far", clip_id="c", near=1.2, far=1.2)], HS, CFG)
    assert "degenerate (n=0/120)" in summary_table(runs)


# ---------------- sweep and trigger ----------------
def test_window_sensitivity_flags_a_sweep_that_is_the_whole_clip_everywhere():
    d = np.full(100, 0.05)
    scn = dataclasses.replace(HUG, success={"type": "none"})
    r = window_sensitivity(scn, d, [], taus=(0.2, 0.35), ks=(3, 5))
    assert (
        r["degenerate"]
        and r["n_cells_window_is_whole_clip"] == r["n_cells"]
        and "DEGENERATE" in r["summary"]
        and "WHOLE CLIP" in r["summary"]
    )


def test_hug_diagnostics_whole_clip_trigger_is_flagged_and_tight_trigger_is_not():
    # hand gap 0.1 m in frames 40-80, 1.2 m elsewhere; the hug trigger (tau 0.3) is built on the
    # wrist-to-box distance
    clip = make_clip(method="m", clip_id="c", near=0.1, far=0.3)
    runs = run_report([clip], HUG, CFG)
    hd = runs[0].result["hug_diagnostics"]
    hum = hd["human_distance"]["wrist_to_torso_box"]
    assert hum["min_m"] <= hum["median_m"] <= hum["max_m"] and hum["n_frames"] == 120
    tight = next(t for t in hd["triggers"] if t["name"] == "tight: wrist-to-box")
    assert not tight["covers_whole_clip"] and 0 < tight["n_window_frames"] < 120
    cur = next(t for t in hd["triggers"] if t["name"].startswith("current"))
    assert cur["tau_m"] == HUG.tau_m  # the current trigger stays, labelled
    assert tight["tau_m"] == pytest.approx(
        hum["min_m"] + 0.5 * (hum["median_m"] - hum["min_m"])
    )  # computed from the human series, not typed


def test_whole_clip_current_trigger_adds_a_warning():
    clip = make_clip(method="m", clip_id="c", near=0.05, far=0.05)
    loose = dataclasses.replace(
        HUG, tau_m=2.0
    )  # a threshold above every human distance: window = whole clip
    r = run_report([clip], loose, CFG)[0].result
    assert r["hug_diagnostics"]["current_trigger_window"]["covers_whole_clip"]
    assert any("DEGENERATE trigger" in w for w in r["warnings"])


def test_trigger_sweep_counts_window_frames():
    d = np.r_[np.full(20, 1.0), np.full(30, 0.1), np.full(20, 1.0)]
    g = {
        (x["tau_m"], x["k_frames"]): x
        for x in trigger_sweep(d, HUG, 30.0, taus=(0.2, 0.5), ks=(3,))
    }
    assert (
        g[(0.2, 3)]["n_window_frames"] == 30
        and g[(0.2, 3)]["start_frame"] == 20
        and not g[(0.2, 3)]["covers_whole_clip"]
    )


# ---------------- PDF wrist pairs ----------------
def test_crossed_pair_carries_the_contact_and_any_pair_finds_it():
    clip = swap_agent2_wrists(make_clip(method="gmr", clip_id="c"))
    r = run_report([clip], HS, CFG)[0].result["whole_clip"]
    bp = r["f1_wrist_pdf"]["by_pair"]
    n = {k: v["tau_0.2"]["n_contact_frames"] for k, v in bp.items()}
    assert n == {"left_left": 0, "right_right": 0, "left_right": 0, "right_left": 40}
    assert (
        r["f1_wrist_pdf"]["tau_0.2"]["n_contact_frames"] == 0
    )  # existing LL+RR reading: nothing to find
    assert r["f1_wrist_pdf"]["pair_choices"]["LR+RL pooled"]["tau_0.2"]["n_contact_frames"] == 40
    a = r["f1_wrist_pdf_any_pair"]["tau_0.2"]
    assert a["n_contact_frames"] == 40 and a["f1"] == 1.0 and not a["degenerate"]
    st = r["f1_wrist_pdf"]["pair_stats"]["right_left"]
    assert st["human"]["min_m"] == pytest.approx(0.1) and st["human"]["closest_frame"] in range(
        40, 80
    )


def test_any_pair_equals_min_of_the_four_pairs_and_matches_independent_f1():
    clip = swap_agent2_wrists(make_clip(method="m", clip_id="c", robot_gap=(0.1, 1.2, (50, 80))))
    h1, h2 = human_keypoints(clip.pos_h1), human_keypoints(clip.pos_h2)
    d4 = wrist_pair_distances(h1, h2)
    assert set(d4) == set(HAND_PAIRS)
    np.testing.assert_allclose(
        hand_to_hand_min(h1, h2), np.min(np.stack(list(d4.values())), axis=0)
    )
    r = run_report([clip], HS, CFG)[0].result["whole_clip"]["f1_wrist_pdf_any_pair"]["tau_0.2"]
    assert r["tp"] + r["fn"] == 40 and r["tp"] == 30  # robot reaches in 50-80 only


def test_pdf_text_reports_each_pair_choice_and_the_reproduction_verdict():
    runs = run_report([swap_agent2_wrists(make_clip(method="gmr", clip_id="c"))], HS, CFG)
    t = pdf_wrist_text(runs, expect=("gmr", 0.2, 0.586))
    for s in (
        "LL",
        "RR",
        "LR",
        "RL",
        "LL+RR pooled",
        "LR+RL pooled",
        "all four pooled",
        "any pair",
        "does NOT reproduce",
        "NOT EVALUABLE",
        "GUESS",
    ):
        assert s in t


# ---------------- hand-to-hand gap ----------------
def test_hand_gap_block_in_window_and_at_human_closest():
    dh = np.r_[np.full(10, 1.0), np.full(10, 0.2), np.full(10, 1.0)]
    dr = dh + 0.1
    b = hand_gap_block(dr, dh, np.arange(30) >= 10, 0.5, 30.0)
    mask_ok = np.arange(30) >= 10
    assert b["in_window"]["n_frames"] == int(mask_ok.sum()) and b["in_window"][
        "robot_mean_m"
    ] == pytest.approx(dr[mask_ok].mean())
    assert b["in_window"]["abs_err_vs_scaled_human_mean_m"] == pytest.approx(
        np.abs(dr[mask_ok] - 0.5 * dh[mask_ok]).mean()
    )
    c = b["at_human_closest"]
    assert (
        c["human_gap_m"] == pytest.approx(0.2)
        and c["human_gap_scaled_m"] == pytest.approx(0.1)
        and c["robot_gap_m"] == pytest.approx(0.3)
    )


def test_hug_text_has_the_hand_to_hand_columns_and_the_labelled_wrist_to_box_gap():
    runs = run_report([make_clip(method="m", clip_id="c", near=0.1, far=0.3)], HUG, CFG)
    t = hug_diagnostics_text(
        runs, {"m": {"hand_gap": {"mean_abs_err_cm": 10.61, "contact_t_s": 2.1}}}
    )
    assert (
        "H4. HAND-TO-HAND GAP" in t
        and "wrist-to-box gap m (win)" in t
        and "10.61" in t
        and "H2." in t
        and "H3." in t
    )
    assert "wrist-to-box gap m (win)" in summary_table(
        runs
    ) and "hand-to-hand gap m (win)" in summary_table(runs)


# ---------------- inter-robot penetration ----------------
def test_penetration_detail_names_the_worst_pair_radii_and_exclusion():
    names = ["pelvis", "wrist", "head"]
    a = np.zeros((4, 3, 3))
    b = np.zeros((4, 3, 3))
    a[:, 0] = (0, 0, 0)
    a[:, 1] = (1, 0, 0)
    a[:, 2] = (0, 0, 1)
    b[:] = (5, 5, 5)
    b[:, 0] = (1.04, 0, 0)  # robot2 pelvis 4 cm from robot1 wrist: an EXCLUDED pair (wrist x torso)
    b[2, 2] = (
        0.0,
        0.0,
        1.0 + 0.05,
    )  # robot2 head 5 cm from robot1 head at frame 2: NOT excluded, deeper
    ra = rb = np.array([0.10, 0.05, 0.09])
    d = penetration_detail(a, b, ra, rb, [(1, 0)], names, 2.0, 10.0, {"wrist": "VERIFIED"})
    w, ex, ne = d["worst_pair_all"], d["worst_excluded_pair"], d["worst_non_excluded_pair"]
    # head x head: 0.09 + 0.09 - 0.05 = 13 cm, not excluded -> it is the worst pair overall; the
    # excluded wrist x pelvis is 0.05 + 0.10 - 0.04 = 11 cm
    assert (
        (w["robot1_link"], w["robot2_link"], w["frame"]) == ("head", "head", 2)
        and not w["excluded"]
        and not d["worst_pair_is_excluded"]
    )
    assert (
        w["max_depth_cm"] == pytest.approx(13.0)
        and w["radius1_label"] == "ESTIMATE"
        and w["centre_distance_cm_at_max"] == pytest.approx(5.0)
    )
    assert (ex["robot1_link"], ex["robot2_link"], ex["excluded"]) == (
        "wrist",
        "pelvis",
        True,
    ) and ex["max_depth_cm"] == pytest.approx(11.0)
    assert ex["radius1_label"] == "VERIFIED" and ex["radius2_label"] == "ESTIMATE"
    assert ne["max_depth_cm"] == pytest.approx(13.0) and d["n_excluded_pairs"] == 1
    assert d["worst_pair_all"]["max_depth_cm"] == max(t["max_depth_cm"] for t in d["top_pairs"])


def test_penetration_text_puts_the_json_values_beside_ours():
    clip = make_clip(method="m", clip_id="c", near=0.1, far=0.3)
    pos2 = clip.pos_r2.copy()
    pos2[:] = clip.pos_r1 + 0.02  # every link of robot 2 on top of robot 1
    clip = dataclasses.replace(clip, pos_r2=pos2)
    runs = run_report([clip], HUG, CFG)
    t = penetration_text(
        runs,
        {
            "m": {
                "robot_penetration": {"max_depth_cm": 9.61},
                "robot_robot_penetration": {"deepest_cm": 9.61},
            }
        },
    )
    assert (
        "worst overall" in t
        and "ESTIMATE" in t
        and "json 9.61/9.61" in t
        and ("EXCLUDED" in t or "NOT excluded" in t)
    )


# ---------------- spacing ----------------
def test_table_cells_are_separated_in_every_table():
    runs = run_report([make_clip(method=m, clip_id="c") for m in ("a", "b")], HUG, CFG)
    text = summary_table(runs) + "\n" + comparison_tables(runs) + "\n" + hug_diagnostics_text(runs)
    assert not re.search(r"\(n=\d+/\d+\)\S", text) and "successF1" not in text
    lines = [ln for ln in summary_table(runs).splitlines() if ln.startswith(("a ", "b "))]
    assert lines and all(ln.count(" | ") == 18 for ln in lines)
