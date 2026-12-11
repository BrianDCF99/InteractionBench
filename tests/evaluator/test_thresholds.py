"""Threshold ownership, part 1 (Python side): `tuned` follows the basis (item 2), a basis per
threshold in the scenario files and in configs/thresholds.yaml,
loaded and written into report.json and the CSV exports (item 1), and the origin of every value,
default or user, with its file, hash and where it came from
(item 3). Nothing here changes a threshold or a metric value: the last tests pin the values."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from evaluator_paths import PKG as ROOT

from evalkit import thresholds as TH
from evalkit.cli import main
from evalkit.export_long import LONG_COLUMNS, long_rows
from evalkit.ib_physics import FALL_MIN_S, FALL_Z_M, TORSO_FORCE_N, physics_thresholds
from evalkit.metrics import physics as PHYS
from evalkit.metrics.interaction import DEFAULT_F1_TAUS_M
from evalkit.metrics.kinematic import DEFAULT_CONTACT_TOLERANCE_CM, DEFAULT_THETA_M_S, NEAR_GROUND_M
from evalkit.registry import resolve
from evalkit.report import CSV_COLUMNS, csv_rows, json_records, run_report
from evalkit.robot_config import load_robot_config
from evalkit.runner import run_clip
from evalkit.scenarios import scenario as SC
from evalkit.scenarios.scenario import (
    BUILTIN_DIR,
    load_scenario,
    scenario_from_dict,
    untuned_warning,
)
from evalkit.serve import rules_page_yaml
from evalkit.summary import builtin_row_title
from evalkit.synthetic import make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
SHIPPED = ("handshake", "hug", "dance", "reach")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def result(scn="handshake", **kw):
    return run_clip(make_clip(), load_scenario(scn) if isinstance(scn, str) else scn, CFG, **kw)


def scenario_doc(name="hug"):
    return yaml.safe_load((BUILTIN_DIR / f"{name}.yaml").read_text())


def user_scenario(tmp_path, doc, name="mine.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


# ============================================================================================
# item 2: tuned must not read as tuned
@pytest.mark.parametrize("name", SHIPPED)
def test_no_shipped_scenario_reads_as_tuned(name):
    scn = load_scenario(name)
    assert (
        scn.tuned is False and scn.params()["tuned"] is False
    )  # the old key is kept, and it now says what is true
    assert all(e["basis"] != "calibrated" for e in scn.thresholds().values())


def test_tuned_is_true_only_when_every_threshold_is_calibrated():
    d = scenario_doc("hug")
    d["basis"] = {
        k: {"basis": "calibrated", "source": "tuned on clips marked good or bad (a test)"}
        for k in sorted(load_scenario("hug").threshold_values())
    }
    assert scenario_from_dict(d).tuned is True
    d["tuned"] = False  # a file can still say it is not
    assert scenario_from_dict(d).tuned is False
    d2 = scenario_doc("hug")
    d2["tuned"] = True  # a file's own claim cannot make guesses tuned
    assert scenario_from_dict(d2).tuned is False
    d3 = copy.deepcopy(d)
    d3["tuned"] = True
    d3["basis"]["trigger.tau_m"] = {"basis": "guess", "source": "one guess is left"}
    assert scenario_from_dict(d3).tuned is False


def test_the_warning_follows_the_basis_and_the_old_wording_is_gone():
    w = untuned_warning(load_scenario("handshake"))
    assert (
        "untuned" in w
        and "none of its 9 thresholds is calibrated" in w
        and "guess: 6, reported: 3, observed: 0, calibrated: 0" in w
    )
    assert "placeholder" not in w and "stub" not in w
    r = result("handshake")
    assert (
        r["scenario"]["tuned"] is False
        and r["scenario"]["warnings"] == [w]
        and w in r["warnings"] + r["scenario"]["warnings"]
    )
    d = scenario_doc("hug")
    d["basis"] = {
        k: {"basis": "calibrated", "source": "a test"}
        for k in sorted(load_scenario("hug").threshold_values())
    }
    cal = scenario_from_dict(d)
    r2 = run_clip(make_clip(), cal, CFG)
    assert (
        r2["scenario"]["warnings"] == [] and r2["scenario"]["tuned"] is True
    )  # no warning when nothing is uncalibrated


def test_scenario_check_and_summary_say_what_the_thresholds_rest_on(tmp_path):
    from evalkit.io import save_npz
    from evalkit.scenario_check import check_clip, format_check

    npz = save_npz(make_clip(clip_id="377", method="m"), tmp_path / "c.npz")
    r = check_clip("377", npz, None)
    text = format_check(r)
    assert (
        "WARNING: untuned: no threshold of this scenario is calibrated (guess: 6, reported: 3"
        in text
        and "placeholder" not in text
    )


# ============================================================================================
# item 1: a basis per threshold
@pytest.mark.parametrize("name", SHIPPED)
def test_every_threshold_of_every_shipped_scenario_has_a_stated_basis(name):
    scn = load_scenario(name)
    assert set(scn.threshold_values()) <= set(scn.basis), (
        "a threshold without an entry in the scenario file's basis block"
    )
    for k, e in scn.thresholds().items():
        assert (
            e["basis"] in TH.BASES
            and len(e["basis_source"]) > 10
            and e["basis_source"] != TH.NOT_STATED
        ), k


def test_reported_for_the_pdf_values_and_guess_for_the_rest():
    hs, hug = load_scenario("handshake").thresholds(), load_scenario("hug").thresholds()
    assert {k: e["basis"] for k, e in hs.items() if k.startswith("success.")} == {
        "success.dist_m": "reported",
        "success.min_frames": "reported",
        "success.max_std_m": "reported",
    }
    assert {k: e["basis"] for k, e in hug.items() if k.startswith("success.")} == {
        "success.dist_m": "reported",
        "success.min_frames": "reported",
        "success.wrists": "guess",
        "success.agents": "guess",
    }
    for scn in (hs, hug):
        assert all(
            e["basis"] == "guess"
            for k, e in scn.items()
            if k.startswith(("trigger.", "phases.", "torso_box."))
        )  # window parameters: every one a guess
    assert (
        "Beyond Mimicry" in hs["success.dist_m"]["basis_source"]
        and "docs/metrics.pdf" in hs["success.dist_m"]["basis_source"]
    )
    assert (
        hs["success.dist_m"]["value"] == 0.3
        and hs["success.min_frames"]["value"] == 10
        and hug["success.dist_m"]["value"] == 0.45
        and hug["success.min_frames"]["value"] == 3
    )


def test_the_global_thresholds_have_the_right_basis():
    g = TH.load_global_basis()
    reported = {
        "skating.near_ground_m",
        "f1.taus_m",
        "fall.rule",
        "fall.rule_a.pelvis_z_m",
        "fall.rule_a.min_duration_s",
        "fall.rule_c.height_error_m",
        "fall.rule_c.rotation_error_rad",
        "large_angle.threshold_rad",
    }
    guess = {
        "skating.theta_m_s",
        "floor.height_m",
        "contact.tolerance_cm",
        "fall.rule_a.torso_force_n",
        "fall.custom.pelvis_z_m",
        "fall.custom.min_duration_s",
        "fall.custom.torso_force_n",
    }
    assert {k for k, v in g.items() if v["basis"] == "reported"} == reported and {
        k for k, v in g.items() if v["basis"] == "guess"
    } == guess
    assert "docs/scope.md" in g["fall.rule_a.pelvis_z_m"]["source"] and "PDF 3.4" in g[
        "fall.rule_c.height_error_m"
    ]["source"].replace("docs/metrics.pdf ", "PDF ")
    assert (
        "our own choice" in g["fall.rule_a.torso_force_n"]["source"]
    )  # the 0.01 N has no source but ours


def test_a_missing_basis_is_a_stated_guess_never_promoted_and_a_bad_one_is_refused(tmp_path):
    d = scenario_doc("hug")
    del d["basis"]
    scn = scenario_from_dict(d)
    assert (
        all(
            e["basis"] == "guess" and e["basis_source"] == TH.NOT_STATED
            for e in scn.thresholds().values()
        )
        and scn.tuned is False
    )
    for bad in (
        {"trigger.tau_m": {"basis": "certain", "source": "x"}},
        {"trigger.tau_m": {"basis": "guess"}},
        {"trigger.tau_x": {"basis": "guess", "source": "x"}},
        {"trigger.tau_m": "guess"},
    ):
        d = scenario_doc("hug")
        d["basis"] = bad
        with pytest.raises(ValueError, match="basis"):
            scenario_from_dict(d)


def test_configs_thresholds_yaml_covers_every_threshold_the_code_reports():
    g = set(TH.load_global_basis())
    seen = {
        k
        for k in result()["meta"]["thresholds"]
        if not k.startswith(("trigger.", "phases.", "success.", "torso_box.", "sanity."))
    } | set(physics_thresholds())
    assert seen == {k for k in g if not k.startswith("fall.custom.")}, (
        seen ^ g
    )  # the custom rule's keys appear only when a custom rule is chosen


def test_the_values_recorded_are_the_values_used():
    t = result(theta=0.3, floor_height=0.01, contact_tolerance_cm=3.0, f1_taus=(0.25, 0.5))["meta"][
        "thresholds"
    ]
    assert (
        t["skating.theta_m_s"]["value"] == 0.3
        and t["floor.height_m"]["value"] == 0.01
        and t["contact.tolerance_cm"]["value"] == 3.0
        and t["f1.taus_m"]["value"] == [0.25, 0.5]
    )
    d = result()["meta"]["thresholds"]
    assert (
        d["skating.theta_m_s"]["value"] == DEFAULT_THETA_M_S
        and d["skating.near_ground_m"]["value"] == NEAR_GROUND_M
        and d["contact.tolerance_cm"]["value"] == DEFAULT_CONTACT_TOLERANCE_CM
    )
    assert (
        d["f1.taus_m"]["value"] == list(DEFAULT_F1_TAUS_M) and d["floor.height_m"]["value"] == 0.0
    )
    p = physics_thresholds()
    assert (
        (
            p["fall.rule_a.pelvis_z_m"]["value"],
            p["fall.rule_a.min_duration_s"]["value"],
            p["fall.rule_a.torso_force_n"]["value"],
        )
        == (FALL_Z_M, FALL_MIN_S, TORSO_FORCE_N)
        == (0.45, 0.2, 0.01)
    )
    assert (
        (
            p["fall.rule_c.height_error_m"]["value"],
            p["fall.rule_c.rotation_error_rad"]["value"],
            p["large_angle.threshold_rad"]["value"],
        )
        == (PHYS.FALL_Z_M, PHYS.FALL_ROT_RAD, PHYS.LARGE_ANGLE_RAD)
        == (0.25, 0.8, 0.5)
    )
    assert (
        p["fall.rule_a.pelvis_z_m"]["basis"] == "reported"
        and p["fall.rule_a.torso_force_n"]["basis"] == "guess"
        and p["fall.rule_c.height_error_m"]["basis"] == "reported"
    )


def test_report_json_holds_basis_and_origin_for_every_threshold():
    runs = run_report([make_clip(clip_id="s")], load_scenario("handshake"), CFG)
    rec = json_records(runs)[0]
    th = rec["result"]["meta"]["thresholds"]
    assert {
        "trigger.tau_m",
        "success.dist_m",
        "skating.theta_m_s",
        "skating.near_ground_m",
        "floor.height_m",
        "contact.tolerance_cm",
        "f1.taus_m",
    } <= set(th)
    for k, e in th.items():
        assert (
            e["basis"] in TH.BASES
            and e["basis_source"]
            and e["origin"]["kind"] in ("default", "user")
            and "value" in e
        ), k
    assert (
        rec["result"]["meta"]["threshold_summary"].startswith("guess: ")
        and rec["result"]["scenario"]["basis_summary"]
        == "guess: 6, reported: 3, observed: 0, calibrated: 0"
    )
    json.dumps(rec, allow_nan=False)  # strict JSON


def test_csv_exports_carry_the_thresholds_basis_and_origin(tmp_path):
    runs = run_report([make_clip(clip_id="s")], load_scenario("handshake"), CFG)
    rows = csv_rows(runs)
    assert CSV_COLUMNS[-3:] == ["threshold", "threshold_basis", "threshold_origin"]
    skate = next(
        r for r in rows if r["metric"].startswith("foot_skating.") and r["scope"] == "whole_clip"
    )
    assert (
        skate["threshold"] == "skating.theta_m_s=0.2 m/s; skating.near_ground_m=0.05 m"
        and skate["threshold_basis"] == "guess; reported"
        and skate["threshold_origin"] == "default; default"
    )
    f1 = next(r for r in rows if r["metric"].startswith("f1.tau_0.35"))
    assert f1["threshold"] == "f1.taus_m=[0.2, 0.35, 0.5] m" and f1["threshold_basis"] == "reported"
    assert (
        next(r for r in rows if r["metric"].startswith("awd"))["threshold"] == ""
    )  # a metric with no threshold has none
    keys = resolve("quick,foot_skating_duration,task_success,contact_prf1")
    lrows, _ = long_rows(json_records(runs), keys)
    assert LONG_COLUMNS[-3:] == ["threshold", "threshold_basis", "threshold_origin"]
    ts = next(r for r in lrows if r["key"] == "task_success")
    assert (
        ts["threshold"]
        == "success.dist_m=0.3 m; success.min_frames=10 frames; success.max_std_m=0.15 m; trigger.tau_m=0.35 m; trigger.k_frames=5 frames; trigger.margin_m=0.05 m"  # noqa: E501 (retained literal/expectation)
    )
    assert ts["threshold_basis"] == "reported; reported; reported; guess; guess; guess" and ts[
        "threshold_origin"
    ] == "; ".join(["default"] * 6)
    old = json_records(runs)
    for r in old:
        del r["result"]["meta"][
            "thresholds"
        ]  # a report made before this change: said so, never assumed
    assert (
        next(r for r in long_rows(old, keys)[0] if r["key"] == "task_success")["threshold_basis"]
        == "not recorded"
    )


# ============================================================================================
# item 3: default or user, and where from
def test_a_shipped_scenario_read_untouched_is_the_default_with_its_file_and_hash():
    scn = load_scenario("handshake")
    for k, e in scn.thresholds().items():
        o = e["origin"]
        assert o == {
            "kind": "default",
            "from": "shipped default",
            "file": "handshake.yaml",
            "sha256": sha(BUILTIN_DIR / "handshake.yaml"),
            "equals_shipped_default": True,
        }, k
    g = result()["meta"]["thresholds"]["skating.theta_m_s"]["origin"]
    assert (
        g["kind"] == "default"
        and g["file"] == "configs/thresholds.yaml"
        and g["sha256"] == sha(TH.GLOBALS_PATH)
        and "kinematic.py" in g["defined_in"]
    )


def test_a_clips_yaml_override_is_a_user_value_for_that_key_only(tmp_path):
    scn = load_scenario("handshake", {"tau_m": 0.4})
    o = scn.thresholds()
    assert (
        scn.tau_m == 0.4
        and o["trigger.tau_m"]["origin"]["kind"] == "user"
        and o["trigger.tau_m"]["origin"]["from"] == "clips.yaml trigger override"
    )
    assert (
        o["trigger.tau_m"]["origin"]["equals_shipped_default"] is False
        and o["trigger.k_frames"]["origin"]["kind"] == "default"
    )
    same = load_scenario("handshake", {"tau_m": 0.35}).thresholds()["trigger.tau_m"]["origin"]
    assert (
        same["kind"] == "user" and same["equals_shipped_default"] is True
    )  # set by the user even if it repeats the default
    cfg = tmp_path / "clips.yaml"
    cfg.write_text('clips:\n  "377": {scenario: handshake, trigger: {k_frames: 7}}\n')
    scn2, origin = SC.scenario_for_clip("377", cfg)
    e = scn2.thresholds()["trigger.k_frames"]
    assert (
        scn2.k_frames == 7
        and e["origin"]["kind"] == "user"
        and e["origin"]["from"] == "clips.yaml override (clips.yaml)"
        and "k_frames" in origin
    )


def test_a_scenario_file_of_the_users_is_a_user_value_with_its_file_and_hash(tmp_path):
    d = scenario_doc("handshake")
    d["success"]["dist_m"] = 0.25
    p = user_scenario(tmp_path, d, "my_handshake.yaml")
    scn = load_scenario(str(p))
    e = scn.thresholds()
    assert all(
        v["origin"]["kind"] == "user"
        and v["origin"]["file"] == "my_handshake.yaml"
        and v["origin"]["sha256"] == sha(p)
        for v in e.values()
    )
    assert (
        e["success.dist_m"]["origin"]["equals_shipped_default"] is False
        and e["success.min_frames"]["origin"]["equals_shipped_default"] is True
    )
    assert e["success.dist_m"]["origin"]["from"] == "scenario file my_handshake.yaml"
    other = user_scenario(
        tmp_path, {**scenario_doc("handshake"), "name": "nothing_like_it"}, "x.yaml"
    )
    assert (
        load_scenario(str(other)).thresholds()["trigger.tau_m"]["origin"]["equals_shipped_default"]
        is None
    )  # no shipped scenario of that name to compare with
    assert (
        load_scenario(str(BUILTIN_DIR / "handshake.yaml")).thresholds()["trigger.tau_m"]["origin"][
            "kind"
        ]
        == "default"
    )  # the shipped file by path is still the default


def test_the_rules_page_is_named_as_the_origin_and_its_values_are_stated_guesses(tmp_path):
    from test_builder import choices

    from evalkit.scenarios.builder import scenario_yaml

    text = rules_page_yaml(scenario_yaml(choices()))
    assert text.endswith("provenance: {created_by: rules_page}\n")
    p = tmp_path / "applied.yaml"
    p.write_text(text)
    scn = load_scenario(str(p))
    for k, e in scn.thresholds().items():
        assert e["origin"]["kind"] == "user" and e["origin"]["from"].startswith(
            "Rules page (scenario file applied.yaml)"
        ), k
        assert (
            e["basis"] == "guess"
            and e["basis_source"] == "set by the user on the Rules page; no source given"
        ), k


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], {}),
        (["--theta", "0.3"], {"skating.theta_m_s": "CLI flag --theta"}),
        (["--theta=0.2"], {"skating.theta_m_s": "CLI flag --theta"}),
        (
            ["--floor-height", "0.01", "--tolerance-cm", "3"],
            {
                "floor.height_m": "CLI flag --floor-height",
                "contact.tolerance_cm": "CLI flag --tolerance-cm",
            },
        ),
    ],
)
def test_cli_flags_are_recorded_as_user_values_even_when_they_repeat_the_default(
    tmp_path, argv, expected
):
    from evalkit.io import save_npz

    npz = save_npz(make_clip(clip_id="377", method="m"), tmp_path / "c.npz")
    assert (
        main(
            [
                "run",
                "--clip",
                str(npz),
                "--scenario",
                "handshake",
                "--out",
                str(tmp_path / "o"),
                "--robot-config",
                str(ROOT / "configs/robots/synthetic.yaml"),
                *argv,
            ]
        )
        == 0
    )
    th = json.loads(next((tmp_path / "o").glob("*.json")).read_text())["meta"]["thresholds"]
    for k in ("skating.theta_m_s", "floor.height_m", "contact.tolerance_cm"):
        if k in expected:
            assert th[k]["origin"]["kind"] == "user" and th[k]["origin"]["from"] == expected[k], k
        else:
            assert (
                th[k]["origin"]["kind"] == "default"
                and th[k]["origin"]["file"] == "configs/thresholds.yaml"
            ), k
    if "--theta" in argv[:1] and argv[1] == "0.3":
        assert (
            th["skating.theta_m_s"]["value"] == 0.3
            and th["skating.theta_m_s"]["origin"]["equals_shipped_default"] is False
        )
    if argv == ["--theta=0.2"]:
        assert th["skating.theta_m_s"]["origin"]["equals_shipped_default"] is True


def test_a_value_the_caller_changed_without_saying_where_is_still_a_user_value():
    th = result(theta=0.5)["meta"]["thresholds"]["skating.theta_m_s"]
    assert (
        th["origin"]["kind"] == "user"
        and "caller argument" in th["origin"]["from"]
        and th["origin"]["equals_shipped_default"] is False
    )
    assert result()["meta"]["thresholds"]["skating.theta_m_s"]["origin"]["kind"] == "default"


def test_the_yes_no_label_says_default_or_user_with_the_value(tmp_path):
    from test_success_margin import hug_clip

    kw = dict(height_ratio=1.0, height_ratio_source="fixed: test")
    assert (
        run_clip(hug_clip(0.6), load_scenario("hug"), CFG, **kw)["in_window"]["success"][
            "box_surface"
        ]["threshold_label"]
        == "at default threshold 0.45 m"
    )
    d = scenario_doc("hug")
    d["success"]["dist_m"] = 0.5
    r = run_clip(hug_clip(0.6), load_scenario(str(user_scenario(tmp_path, d, "h.yaml"))), CFG, **kw)
    assert r["in_window"]["success"]["box_surface"]["threshold_label"] == "at user threshold 0.5 m"
    assert TH.threshold_phrase(0.3, "m", {"kind": "default"}) == "at default threshold 0.3 m"


def test_the_builtin_row_names_the_basis_of_its_thresholds_not_a_blanket_guess():
    h = {
        "success_thresholds": {
            k: {"value": 1, "unit": "", "basis": b, "origin_kind": "default"}
            for k, b in (
                ("success.dist_m", "reported"),
                ("success.min_frames", "reported"),
                ("success.wrists", "guess"),
            )
        }
    }
    assert (
        builtin_row_title(h) == "built-in rule (guess 1, reported 2)"
        and builtin_row_title({}) == "built-in rule (basis not recorded)"
    )
    assert "guessed" not in builtin_row_title(h)


# ============================================================================================
# nothing else changed
def test_the_default_numbers_are_the_numbers_they_were():
    r = result("handshake")
    assert (
        r["meta"]["skating_theta_m_s"] == 0.2
        and r["meta"]["contact_tolerance_cm"] == 2.0
        and r["meta"]["f1_taus_m"] == [0.2, 0.35, 0.5]
        and r["meta"]["floor_height_m"] == 0.0
    )
    s = r["scenario"]
    assert (s["tau_m"], s["k_frames"], s["margin_m"], s["hold_trim_frac"]) == (
        0.35,
        5,
        0.05,
        0.2,
    ) and s["success"] == {
        "type": "handshake",
        "dist_m": 0.3,
        "min_frames": 10,
        "max_std_m": 0.15,
        "std_of": "distance",
    }
    h = result("hug")["scenario"]
    assert (h["tau_m"], h["k_frames"], h["margin_m"], h["torso_depth_m"]) == (
        0.30,
        5,
        0.05,
        0.2,
    ) and h["success"] == {
        "type": "hug",
        "dist_m": 0.45,
        "min_frames": 3,
        "wrists": "any",
        "agents": "any",
    }
