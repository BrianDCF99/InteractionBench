"""The fall rule and the other thresholds that were constants, now in the recorded thresholds
config (configs/thresholds.yaml) and settable by a user's thresholds config
file or by CLI flags: the fall rule (A = InteractionBench's, C = the PDF's, custom = the
reader's), the near-ground cutoff and the F1 taus.

The default rule stays rule A, so existing numbers are unchanged; a chosen rule moves ONLY the
fall time and what is computed relative to it (the "after a fall" marks and
the before / after splits); every whole-clip number stays the same, which
`test_a_fall_rule_moves_only_what_depends_on_the_fall` pins."""

import inspect
import json

import numpy as np
import pytest
import yaml
from evaluator_paths import PKG
from test_adapters import CFG as MINI_CFG
from test_ib_adapter import MODEL, write_fixture
from test_ib_physics import FALL_S, kin_result, write_outcome
from test_thresholds import sha

from evalkit import ib_physics as IP
from evalkit import thresholds as TH
from evalkit.adapters.ib import convert_reference
from evalkit.cli import main
from evalkit.metrics import kinematic as K
from evalkit.metrics import physics as PHYS
from evalkit.metrics.interaction import DEFAULT_F1_TAUS_M
from evalkit.runner import run_clip
from evalkit.scenarios.scenario import load_scenario

ROOT = PKG
CUSTOM_FILE = {
    "thresholds_version": 1,
    "fall_rule": "custom",
    "values": {
        "fall.custom.pelvis_z_m": 0.5,
        "fall.custom.min_duration_s": 0.1,
        "fall.custom.torso_force_n": 5,
    },
}


def write_cfg(tmp_path, doc, name="th.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def block(tmp_path, settings=None, **outcome_kw):
    d = write_fixture(tmp_path)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", MINI_CFG, clip_id="999", method="ib_gmr"
    )
    out = write_outcome(tmp_path / "outcome", d, **outcome_kw)
    return IP.physics_block(
        clip, out, d / MODEL, MINI_CFG, load_scenario("handshake"), kin_result(), settings
    )


# ================================================================================================
# the constants moved into the config
def test_the_constants_are_read_from_the_thresholds_config_and_keep_their_values():
    assert (
        (IP.FALL_Z_M, IP.FALL_MIN_S, IP.TORSO_FORCE_N)
        == (0.45, 0.2, 0.01)
        == tuple(
            TH.default_value(k)
            for k in (
                "fall.rule_a.pelvis_z_m",
                "fall.rule_a.min_duration_s",
                "fall.rule_a.torso_force_n",
            )
        )
    )
    assert (PHYS.FALL_Z_M, PHYS.FALL_ROT_RAD, PHYS.LARGE_ANGLE_RAD) == (0.25, 0.8, 0.5)
    assert (
        K.NEAR_GROUND_M == 0.05
        and DEFAULT_F1_TAUS_M == (0.2, 0.35, 0.5)
        and K.DEFAULT_THETA_M_S == 0.2
        and K.DEFAULT_CONTACT_TOLERANCE_CM == 2.0
    )
    d = yaml.safe_load(TH.GLOBALS_PATH.read_text())["thresholds"]
    assert [
        d[k]["value"]
        for k in (
            "fall.rule_a.pelvis_z_m",
            "fall.rule_a.min_duration_s",
            "fall.rule_a.torso_force_n",
            "fall.rule_c.height_error_m",
            "fall.rule_c.rotation_error_rad",
        )
    ] == [0.45, 0.2, 0.01, 0.25, 0.8]
    assert (
        IP.RULE_A
        == "pelvis below 0.45 m for at least 0.2 s (the rule InteractionBench's docs use; time = start of that stretch)"  # noqa: E501 (retained literal/expectation)
    )  # the words of the default rule did not change
    assert (
        IP.RULE_B
        == "pelvis or torso touching the floor with a contact force above 0.01 N (same docs)"
        and "above 0.25 m" in IP.RULE_C
        and "above 0.8 rad" in IP.RULE_C
    )


def test_the_bases_assigned_before_are_kept_for_every_moved_constant():
    g = TH.load_global_basis()
    assert {
        k: g[k]["basis"]
        for k in (
            "fall.rule_a.pelvis_z_m",
            "fall.rule_a.min_duration_s",
            "fall.rule_c.height_error_m",
            "fall.rule_c.rotation_error_rad",
            "skating.near_ground_m",
            "f1.taus_m",
        )
    } == {
        k: "reported"
        for k in (
            "fall.rule_a.pelvis_z_m",
            "fall.rule_a.min_duration_s",
            "fall.rule_c.height_error_m",
            "fall.rule_c.rotation_error_rad",
            "skating.near_ground_m",
            "f1.taus_m",
        )
    }
    assert (
        g["fall.rule_a.torso_force_n"]["basis"] == "guess" and g["fall.rule"]["basis"] == "reported"
    )
    sig = inspect.signature(run_clip).parameters
    assert sig["theta"].default == TH.default_value("skating.theta_m_s") and sig[
        "contact_tolerance_cm"
    ].default == TH.default_value("contact.tolerance_cm")


def test_cli_defaults_equal_the_config_defaults():

    from evalkit.cli import main as _m  # noqa: F401

    text = (ROOT / "cli.py").read_text()
    for flag, key in (
        ('"--theta", type=float, default=0.2', "skating.theta_m_s"),
        ('"--tolerance-cm", type=float, default=2.0', "contact.tolerance_cm"),
        ('"--floor-height", type=float, default=0.0', "floor.height_m"),
    ):
        assert flag in text and TH.default_value(key) == float(flag.split("default=")[1])


# ================================================================================================
# the settings: defaults, a config file, flags
def test_default_settings_are_rule_a_with_the_shipped_numbers():
    s = TH.ThresholdSettings.load()
    r = s.fall_rule()
    assert (r.rule, r.pelvis_z_m, r.min_duration_s, r.torso_force_n, r.is_default) == (
        "A",
        0.45,
        0.2,
        None,
        True,
    )
    e = s.entry("fall.rule_a.pelvis_z_m")
    assert (
        e["origin"]["kind"] == "default"
        and e["origin"]["sha256"] == sha(TH.GLOBALS_PATH)
        and e["basis"] == "reported"
    )


def test_a_config_file_sets_values_with_origin_file_name_and_hash_and_a_stated_basis(tmp_path):
    p = write_cfg(
        tmp_path,
        {
            **CUSTOM_FILE,
            "values": {
                **CUSTOM_FILE["values"],
                "skating.near_ground_m": {
                    "value": 0.06,
                    "basis": "observed",
                    "source": "measured on the sole heights of clip 377",
                },
                "f1.taus_m": [0.25, 0.5],
            },
        },
    )
    s = TH.ThresholdSettings.load(p)
    assert s.fall_rule() == TH.FallRule("custom", 0.5, 0.1, 5.0, 0.25, 0.8, 0.01, False)
    for k in ("fall.custom.pelvis_z_m", "fall.custom.min_duration_s", "fall.custom.torso_force_n"):
        e = s.entry(k)
        assert (
            e["origin"]["kind"] == "user"
            and e["origin"]["file"] == "th.yaml"
            and e["origin"]["sha256"] == sha(p)
            and e["origin"]["from"] == "thresholds config file th.yaml"
        )
        assert e["basis"] == "guess" and "set by the user in th.yaml" in e["basis_source"]
    n = s.entry("skating.near_ground_m")
    assert (
        n["value"] == 0.06
        and n["basis"] == "observed"
        and n["basis_source"] == "measured on the sole heights of clip 377"
        and n["origin"]["kind"] == "user"
    )
    assert (
        s.entry("f1.taus_m")["value"] == [0.25, 0.5]
        and s.entry("skating.theta_m_s")["origin"]["kind"] == "default"
    )
    fr = s.entry.__self__._rule_entry()
    assert fr["value"] == "custom" and fr["basis"] == "guess" and fr["origin"]["file"] == "th.yaml"


def test_flags_outrank_the_file_and_a_flag_that_repeats_the_default_is_still_a_user_value(tmp_path):
    p = write_cfg(
        tmp_path,
        {
            "thresholds_version": 1,
            "values": {"skating.near_ground_m": 0.07, "skating.theta_m_s": 0.3},
        },
    )
    s = TH.ThresholdSettings.load(
        p,
        {
            "skating.near_ground_m": (0.06, "CLI flag --near-ground"),
            "skating.theta_m_s": (0.2, "CLI flag --theta"),
        },
    )
    assert (
        s.value("skating.near_ground_m") == 0.06
        and s.origin("skating.near_ground_m")["from"] == "CLI flag --near-ground"
    )
    assert (
        s.value("skating.theta_m_s") == 0.2
        and s.origin("skating.theta_m_s")["kind"] == "user"
        and s.origin("skating.theta_m_s")["equals_shipped_default"] is True
    )
    s2 = TH.ThresholdSettings.load(None, cli_fall_rule="C")
    assert (
        s2.fall_rule().rule == "C" and s2.entry("fall.rule", None)
        if False
        else s2._rule_entry()["origin"]["from"] == "CLI flag --fall-rule"
    )
    assert s2._rule_entry()["basis"] == "reported" and "PDF" in s2._rule_entry()["basis_source"]


@pytest.mark.parametrize(
    "doc, why",
    [
        ({"thresholds_version": 2}, "thresholds_version"),
        ({"fall_rule": "B"}, "fall_rule must be one of"),
        ({"nonsense": 1}, "top-level keys"),
        ({"values": {"fall.rule_a.nonsense": 1}}, "not a threshold you can set"),
        ({"values": {"skating.near_ground_m": -1}}, "above 0"),
        ({"values": {"skating.near_ground_m": "x"}}, "must be a number"),
        ({"values": {"f1.taus_m": []}}, "non-empty list"),
        ({"values": {"f1.taus_m": [0.2, -1]}}, "above 0"),
        (
            {
                "values": {
                    "skating.near_ground_m": {"value": 0.06, "basis": "certain", "source": "x"}
                }
            },
            "basis",
        ),
        ({"values": {"skating.near_ground_m": {"value": 0.06, "extra": 1}}}, "allowed fields"),
        ({"fall_rule": "custom"}, "needs fall.custom.pelvis_z_m"),
        (
            {"fall_rule": "custom", "values": {"fall.custom.pelvis_z_m": 0.5}},
            "needs fall.custom.pelvis_z_m",
        ),
        ({"values": {"fall.custom.pelvis_z_m": 0.5}}, "is not custom"),
        (
            {
                "fall_rule": "custom",
                "values": {"fall.custom.pelvis_z_m": 0.5, "fall.custom.min_duration_s": 0},
            },
            "above 0",
        ),
        (
            {
                "fall_rule": "custom",
                "values": {
                    "fall.custom.pelvis_z_m": 0.5,
                    "fall.custom.min_duration_s": 0.1,
                    "fall.custom.torso_force_n": -1,
                },
            },
            "at least 0",
        ),
    ],
)
def test_a_bad_thresholds_config_is_refused_with_the_reason(tmp_path, doc, why):
    with pytest.raises(ValueError, match=why):
        TH.ThresholdSettings.load(write_cfg(tmp_path, doc))


def test_a_missing_file_and_json_are_handled(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        TH.ThresholdSettings.load(tmp_path / "nope.yaml")
    p = tmp_path / "t.json"
    p.write_text(json.dumps(CUSTOM_FILE))
    assert TH.ThresholdSettings.load(p).fall_rule().rule == "custom"


# ================================================================================================
# the fall time follows the rule
def test_the_default_block_is_unchanged_and_names_the_default_rule(tmp_path):
    f = block(tmp_path)["fall"]
    assert (
        f["robot1"]["time_s"] == pytest.approx(FALL_S)
        and f["robot1"]["rule"] == IP.RULE_A
        and f["first_fall_frame"] == 3
    )
    assert (
        f["rule_selected"]["rule"] == "A"
        and f["rule_selected"]["is_default"] is True
        and f["rule_selected"]["text"] == IP.RULE_A
    )
    assert f["default_rule"]["first_fall_time_s"] == f["first_fall_time_s"] and f["default_rule"][
        "robot2"
    ] == {"fell": False, "time_s": None}


def test_a_custom_rule_changes_the_fall_time_and_the_default_stays_beside_it(tmp_path):
    """The pelvis dips for 0.15 s: not a fall by rule A (needs 0.2 s) and a fall by a custom rule
    that needs 0.1 s."""
    s = TH.ThresholdSettings.load(
        write_cfg(
            tmp_path,
            {
                "fall_rule": "custom",
                "values": {"fall.custom.pelvis_z_m": 0.5, "fall.custom.min_duration_s": 0.1},
            },
        )
    )
    b = block(tmp_path / "a", s, dip_only=0.15)
    f = b["fall"]
    assert (
        f["robot1"]["fell"]
        and f["robot1"]["time_s"] == pytest.approx(FALL_S)
        and f["first_fall_time_s"] == pytest.approx(FALL_S)
    )
    assert (
        f["rule_selected"]["rule"] == "custom"
        and f["rule_selected"]["is_default"] is False
        and f["robot1"]["rule"].startswith("your rule: pelvis below 0.5 m for at least 0.1 s")
    )
    assert (
        f["default_rule"]["first_fall_time_s"] is None and f["default_rule"]["text"] == IP.RULE_A
    )  # by the default rule A it did not fall
    default = block(tmp_path / "b", None, dip_only=0.15)["fall"]
    assert default["robot1"]["fell"] is False and default["first_fall_time_s"] is None


def test_the_optional_floor_force_counts_a_contact_as_a_fall_whichever_comes_first(tmp_path):
    """The pelvis never goes below 0.05 m, but the fixture presses 10 N on the floor from the
    moment the pelvis is down (0.1 s)."""

    def cfg(force):
        return {
            "fall_rule": "custom",
            "values": {
                "fall.custom.pelvis_z_m": 0.05,
                "fall.custom.min_duration_s": 0.1,
                **({"fall.custom.torso_force_n": force} if force is not None else {}),
            },
        }

    touch = block(tmp_path / "a", TH.ThresholdSettings.load(write_cfg(tmp_path, cfg(5))))["fall"]
    assert touch["robot1"]["fell"] and touch["robot1"]["time_s"] == pytest.approx(
        FALL_S, abs=1e-9
    )  # the first tick with the floor force above 5 N
    assert (
        block(tmp_path / "b", TH.ThresholdSettings.load(write_cfg(tmp_path, cfg(50))))["fall"][
            "robot1"
        ]["fell"]
        is False
    )  # 10 N is below 50 N
    assert (
        block(tmp_path / "c", TH.ThresholdSettings.load(write_cfg(tmp_path, cfg(None))))["fall"][
            "robot1"
        ]["fell"]
        is False
    )  # no force condition: the pelvis height decides
    both = block(
        tmp_path / "d",
        TH.ThresholdSettings.load(
            write_cfg(
                tmp_path,
                {
                    "fall_rule": "custom",
                    "values": {
                        "fall.custom.pelvis_z_m": 0.95,
                        "fall.custom.min_duration_s": 0.05,
                        "fall.custom.torso_force_n": 5,
                    },
                },
            )
        ),
    )["fall"]
    assert both["robot1"]["time_s"] == pytest.approx(
        0.0
    )  # the pelvis is below 0.95 m from the first state: that is earlier than the contact


def test_rule_c_uses_the_pdf_frame_resolution_and_its_own_numbers(tmp_path):
    b = block(tmp_path, TH.ThresholdSettings.load(None, cli_fall_rule="C"))
    f = b["fall"]
    assert f["rule_selected"]["rule"] == "C" and f["robot1"]["rule"] == IP.RULE_C
    assert f["robot1"]["time_s"] == f["robot1"]["pdf_rule_time_s"] and f["robot1"]["fell"] is (
        f["robot1"]["pdf_rule_first_frame"] is not None
    )
    assert (
        f["first_fall_frame"] == f["robot1"]["pdf_rule_first_frame"]
    )  # frame resolution: the PDF's frame, not a time rounded up
    assert (
        f["default_rule"]["first_fall_time_s"] == pytest.approx(FALL_S)
        and f["robot2"]["fell"] is False
    )
    loose = block(
        tmp_path / "l",
        TH.ThresholdSettings.load(
            write_cfg(
                tmp_path,
                {
                    "values": {
                        "fall.rule_c.height_error_m": 5.0,
                        "fall.rule_c.rotation_error_rad": 3.0,
                    }
                },
            ),
            cli_fall_rule="C",
        ),
    )["fall"]
    assert (
        loose["robot1"]["fell"] is False
        and loose["robot1"]["rule"].startswith("PDF 3.4")
        and "above 5.0 m" in loose["robot1"]["rule"]
    )


def test_rule_a_with_the_users_own_numbers_says_so(tmp_path):
    f = block(
        tmp_path,
        TH.ThresholdSettings.load(
            write_cfg(
                tmp_path,
                {"values": {"fall.rule_a.min_duration_s": 0.4, "fall.rule_a.pelvis_z_m": 0.6}},
            )
        ),
    )["fall"]
    assert (
        f["rule_selected"]["rule"] == "A"
        and f["rule_selected"]["is_default"] is False
        and "rule A with your numbers; the shipped rule A is 0.45 m for 0.2 s"
        in f["robot1"]["rule"]
    )
    assert f["default_rule"]["text"] == IP.RULE_A


# ================================================================================================
# what a rule change moves, and what it must not
FALL_RELATIVE = (
    "/fall/",
    "/interaction/first_fall_time_s",
    "/interaction/window_frames_after_first_fall",
    "/interaction/window_frames_before_first_fall",
    "/interaction/hand_gap_cm/mark",
    "/interaction/hand_gap_cm/measured_after_a_fall",
    "/interaction/success/mark",
    "/interaction/hand_gap_cm/physics_window_mean_before_fall",
    "/interaction/hand_gap_cm/physics_window_mean_after_fall",
    "/tracking/all_frames_after_a_fall",
    "/tracking/before_first_fall",
    "/tracking/frames_after_first_fall",
    "/tracking/frames_before_first_fall",
    "/contact_force/after_a_fall",
    "/contact_force/robot_robot/ticks_with_contact_after_fall",
    "/contact_force/robot1/floor_vertical_mean_before_fall_n",
    "/contact_force/robot1/floor_vertical_mean_after_fall_n",
    "/contact_force/robot2/floor_vertical_mean_before_fall_n",
    "/contact_force/robot2/floor_vertical_mean_after_fall_n",
    "/thresholds/",
)


def walk(a, b, p=""):
    if type(a) is not type(b):
        yield p
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            yield from (
                [p + "/" + k] if (k not in a or k not in b) else walk(a[k], b[k], p + "/" + k)
            )
    elif isinstance(a, list):
        yield from (
            [p]
            if len(a) != len(b)
            else (q for x, y in zip(a, b, strict=False) for q in walk(x, y, p))
        )
    elif a != b:
        yield p


def test_a_fall_rule_moves_only_what_depends_on_the_fall(tmp_path):
    base = block(tmp_path / "a")
    for i, doc in enumerate(
        (
            {
                "fall_rule": "custom",
                "values": {"fall.custom.pelvis_z_m": 0.05, "fall.custom.min_duration_s": 0.1},
            },  # no fall at all: every mark disappears
            {
                "fall_rule": "custom",
                "values": {"fall.custom.pelvis_z_m": 0.95, "fall.custom.min_duration_s": 0.05},
            },  # a fall from the first state
            {"fall_rule": "C"},
        )
    ):
        other = block(
            tmp_path / f"b{i}", TH.ThresholdSettings.load(write_cfg(tmp_path, doc, f"t{i}.yaml"))
        )
        changed = sorted(
            {q for q in walk(base, other) if q and q != "/source/outcome_dir"}
        )  # (the outcome folders differ between the runs of this test)
        assert changed, "the rule did not change anything: the test would prove nothing"
        outside = [q for q in changed if not q.startswith(FALL_RELATIVE)]
        assert outside == [], (
            f"a fall rule changed a number that does not depend on the fall: {outside}"
        )
        assert (
            other["interaction"]["success"]["physics"] == base["interaction"]["success"]["physics"]
        )
        after = other["interaction"]["window_frames_after_first_fall"]
        mark = other["interaction"]["success"]["mark"]
        if after:
            assert f"Includes {after} window frames at or after a fall" in mark
        else:
            assert mark is None
        for key in (
            "/tracking/all_frames",
            "/interaction/hand_gap_cm/kinematic_reference_window_mean",
            "/interaction/hand_gap_cm/physics_window_mean",
            "/contact_force/robot_robot/ticks_with_contact",
            "/contact_force/robot_robot/contact_rows",
            "/contact_force/robot1/ticks_with_floor_contact",
            "/interaction/window_frames",
        ):
            assert not any(q == key or q.startswith(key + "/") for q in changed), (
                key
            )  # the whole-clip numbers did not move


def test_the_marks_recompute_from_the_rule(tmp_path):
    none = block(
        tmp_path / "a",
        TH.ThresholdSettings.load(
            write_cfg(
                tmp_path,
                {
                    "fall_rule": "custom",
                    "values": {"fall.custom.pelvis_z_m": 0.05, "fall.custom.min_duration_s": 0.1},
                },
            )
        ),
    )
    g = none["interaction"]["hand_gap_cm"]
    assert (
        none["fall"]["first_fall_time_s"] is None
        and g["mark"] is None
        and g["measured_after_a_fall"] is False
        and none["interaction"]["window_frames_after_first_fall"] == 0
    )
    assert block(tmp_path / "b")["interaction"]["hand_gap_cm"]["mark"].startswith(
        "AFTER A FALL: 8 of 9"
    )  # the default rule still marks
    early = block(
        tmp_path / "c",
        TH.ThresholdSettings.load(
            write_cfg(
                tmp_path,
                {
                    "fall_rule": "custom",
                    "values": {"fall.custom.pelvis_z_m": 0.95, "fall.custom.min_duration_s": 0.05},
                },
            )
        ),
    )
    assert (
        early["interaction"]["hand_gap_cm"]["mark"].startswith("AFTER A FALL: 9 of 9")
        and early["tracking"]["before_first_fall"]["status"] == "not_available"
    )


def test_the_block_records_the_rule_and_its_values_with_basis_and_origin_and_the_text_says_so(
    tmp_path,
):
    p = write_cfg(tmp_path, CUSTOM_FILE)
    b = block(tmp_path, TH.ThresholdSettings.load(p))
    t = b["thresholds"]
    assert (
        t["fall.rule"]["value"] == "custom"
        and t["fall.rule"]["basis"] == "guess"
        and t["fall.rule"]["origin"]["file"] == "th.yaml"
    )
    assert {
        k: t[k]["value"]
        for k in (
            "fall.custom.pelvis_z_m",
            "fall.custom.min_duration_s",
            "fall.custom.torso_force_n",
        )
    } == {
        "fall.custom.pelvis_z_m": 0.5,
        "fall.custom.min_duration_s": 0.1,
        "fall.custom.torso_force_n": 5.0,
    }
    assert all(
        t[k]["origin"]["kind"] == "user" and t[k]["basis"] == "guess"
        for k in (
            "fall.custom.pelvis_z_m",
            "fall.custom.min_duration_s",
            "fall.custom.torso_force_n",
        )
    )
    assert (
        t["fall.rule_a.pelvis_z_m"]["origin"]["kind"] == "default"
        and t["large_angle.threshold_rad"]["basis"] == "reported"
    )  # the rest are still the shipped defaults
    d = block(tmp_path / "d")["thresholds"]
    assert (
        d["fall.rule"]["value"] == "A"
        and d["fall.rule"]["origin"]["kind"] == "default"
        and not any(k.startswith("fall.custom.") for k in d)
    )
    json.dumps(b, allow_nan=False)
    from types import SimpleNamespace

    from evalkit.ib_physics import physics_text

    txt = physics_text(
        [
            SimpleNamespace(
                clip_id="999",
                variant="ib_gmr",
                profile="anatomical",
                result={"physics_ib": {"pd": b}},
            )
        ]
    )
    assert (
        "rule custom (headline, your choice): your rule: pelvis below 0.5 m" in txt
        and "first fall by the default rule A" in txt
        and "the numbers above use your rule" in txt
    )


# ================================================================================================
# the CLI and the config file, end to end
def robot_yaml(tmp_path):
    p = tmp_path / "robot.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "robot": "mini",
                "foot_links": list(MINI_CFG.foot_links),
                "derived_links": {
                    k: {"parent": v["parent"], "offset_m": list(v["offset_m"])}
                    for k, v in MINI_CFG.derived_links.items()
                },
                "body_aliases": {k: list(v) for k, v in MINI_CFG.body_aliases.items()},
                "keypoints": dict(MINI_CFG.keypoints),
            }
        )
    )
    return p


def standing_fixture(tmp):
    """write_fixture with a human that stands (heights above 0) and whose right wrists are 0.2 m
    apart, so the CLI's report finds a window and a height ratio."""
    from test_ib_adapter import resync

    from evalkit.keypoints import DEFAULT_HUMAN_KEYPOINTS as KP

    d = write_fixture(tmp)
    path = d / "import" / "joint-motion.json"
    jm = json.loads(path.read_text())
    z = {
        "pelvis": 0.9,
        "head": 1.6,
        "left_shoulder": 1.4,
        "right_shoulder": 1.4,
        "left_elbow": 1.1,
        "right_elbow": 1.1,
        "left_wrist": 0.9,
        "right_wrist": 0.9,
        "left_ankle": 0.1,
        "right_ankle": 0.1,
    }
    y = {
        "left_shoulder": 0.2,
        "left_elbow": 0.25,
        "left_wrist": 0.25,
        "left_ankle": 0.1,
        "right_shoulder": -0.2,
        "right_elbow": -0.25,
        "right_wrist": -0.25,
        "right_ankle": -0.1,
    }
    n = len(jm["times_ns"])
    for i, a in enumerate(sorted(jm["actors"])):
        P = np.zeros((n, 22, 3))
        P[:, :, 2] = 0.9
        P[:, :, 0] = 0.2 * i
        for role, idx in KP.items():
            P[:, idx, 2], P[:, idx, 1] = z[role], y.get(role, 0.0)
        jm["actors"][a]["positions"] = P.tolist()
    path.write_text(json.dumps(jm))
    resync(d)
    return d


def report(tmp_path, *flags, tag="r"):
    d = standing_fixture(tmp_path / f"fx_{tag}")
    rob = robot_yaml(tmp_path)
    out_npz = tmp_path / f"npz_{tag}"
    assert (
        main(
            [
                "convert-ib",
                "--reference",
                str(d / "reference.json"),
                "--model",
                str(d / MODEL),
                "--import-dir",
                str(d / "import"),
                "--clip",
                "999",
                "--out",
                str(out_npz),
                "--robot-config",
                str(rob),
            ]
        )
        == 0
    )
    oc = write_outcome(tmp_path / f"oc_{tag}", d)
    out = tmp_path / f"rep_{tag}"
    assert (
        main(
            [
                "report",
                "--clips",
                str(out_npz / "999_ib_gmr.npz"),
                "--scenario",
                "handshake",
                "--robot-config",
                str(rob),
                "--out",
                str(out),
                "--expect-f1",
                "",
                "--no-plots",
                "--no-color",
                "--height-ratio",
                "1.0",
                "--ib-outcome",
                f"{oc},{d / MODEL}",
                *flags,
            ]
        )
        == 0
    )
    rec = next(
        r
        for r in json.loads((out / "report.json").read_text())
        if r["keypoint_profile"] == "anatomical"
    )
    return rec["result"], out


def test_the_cli_flags_set_the_fall_rule_near_ground_and_f1_taus_and_record_them(tmp_path):
    res, _ = report(
        tmp_path,
        "--fall-rule",
        "custom",
        "--fall-pelvis-z",
        "0.5",
        "--fall-min-seconds",
        "0.1",
        "--fall-force-n",
        "5",
        "--near-ground",
        "0.06",
        "--f1-taus",
        "0.25,0.5",
        tag="f",
    )
    th, ph = res["meta"]["thresholds"], res["physics_ib"]["pd"]
    assert (
        th["skating.near_ground_m"]["value"] == 0.06
        and th["skating.near_ground_m"]["origin"]["from"] == "CLI flag --near-ground"
    )
    assert (
        th["f1.taus_m"]["value"] == [0.25, 0.5]
        and th["f1.taus_m"]["origin"]["from"] == "CLI flag --f1-taus"
    )
    assert (
        res["meta"]["f1_taus_m"] == [0.25, 0.5]
        and set(res["whole_clip"]["f1"]) >= {"tau_0.25", "tau_0.5"}
        and "tau_0.35" not in res["whole_clip"]["f1"]
    )
    assert (
        res["whole_clip"]["foot_skating"]["robot1"]["primary_pdf_definition"]["near_ground_m"]
        == 0.06
    )  # the cutoff was used, not only recorded
    assert (
        "below 0.06 m"
        in res["whole_clip"]["foot_skating"]["robot1"]["primary_pdf_definition"]["definition"]
    )
    f = ph["fall"]
    assert (
        f["rule_selected"]["rule"] == "custom"
        and f["rule_selected"]["values"]["pelvis_z_m"] == 0.5
        and f["robot1"]["time_s"] == pytest.approx(FALL_S)
    )
    assert (
        ph["thresholds"]["fall.custom.pelvis_z_m"]["origin"]["from"] == "CLI flag --fall-pelvis-z"
        and ph["thresholds"]["fall.custom.torso_force_n"]["value"] == 5.0
    )
    assert ph["thresholds"]["fall.rule"]["origin"]["from"] == "CLI flag --fall-rule"


def test_a_thresholds_config_file_works_from_the_cli_and_flags_outrank_it(tmp_path):
    p = write_cfg(
        tmp_path,
        {
            **CUSTOM_FILE,
            "values": {**CUSTOM_FILE["values"], "skating.near_ground_m": 0.07, "f1.taus_m": [0.3]},
        },
    )
    res, _ = report(tmp_path, "--thresholds", str(p), "--near-ground", "0.06", tag="g")
    th, ph = res["meta"]["thresholds"], res["physics_ib"]["pd"]["thresholds"]
    assert (
        th["skating.near_ground_m"]["value"] == 0.06
        and th["skating.near_ground_m"]["origin"]["kind"] == "user"
        and th["skating.near_ground_m"]["origin"]["from"] == "CLI flag --near-ground"
    )
    assert (
        th["f1.taus_m"]["value"] == [0.3]
        and th["f1.taus_m"]["origin"]["file"] == "th.yaml"
        and th["f1.taus_m"]["origin"]["sha256"] == sha(p)
    )
    assert (
        ph["fall.rule"]["value"] == "custom"
        and ph["fall.custom.pelvis_z_m"]["origin"]["from"] == "thresholds config file th.yaml"
    )


def test_the_default_cli_run_is_rule_a_and_the_old_numbers(tmp_path):
    res, _ = report(tmp_path, tag="d")
    ph = res["physics_ib"]["pd"]
    assert ph["fall"]["rule_selected"] == {
        **ph["fall"]["rule_selected"],
        "rule": "A",
        "is_default": True,
    } and ph["fall"]["first_fall_time_s"] == pytest.approx(FALL_S)
    assert res["meta"]["thresholds"]["skating.near_ground_m"]["origin"][
        "kind"
    ] == "default" and set(res["whole_clip"]["f1"]) >= {"tau_0.2", "tau_0.35", "tau_0.5"}
    assert res["whole_clip"]["foot_skating"]["robot1"]["primary_pdf_definition"][
        "definition"
    ].startswith("PDF: frames where a foot below 0.05 m moves")


def test_a_bad_flag_or_file_stops_the_cli_with_the_reason(tmp_path):
    d = standing_fixture(tmp_path / "fx")
    rob = robot_yaml(tmp_path)
    assert (
        main(
            [
                "convert-ib",
                "--reference",
                str(d / "reference.json"),
                "--model",
                str(d / MODEL),
                "--import-dir",
                str(d / "import"),
                "--clip",
                "999",
                "--out",
                str(tmp_path / "n"),
                "--robot-config",
                str(rob),
            ]
        )
        == 0
    )
    base = [
        "report",
        "--clips",
        str(tmp_path / "n" / "999_ib_gmr.npz"),
        "--scenario",
        "handshake",
        "--robot-config",
        str(rob),
        "--out",
        str(tmp_path / "o"),
        "--no-plots",
        "--no-color",
        "--expect-f1",
        "",
        "--height-ratio",
        "1.0",
    ]
    with pytest.raises(SystemExit, match="thresholds: fall_rule custom needs"):
        main([*base, "--fall-rule", "custom"])
    with pytest.raises(SystemExit, match="above 0"):
        main([*base, "--near-ground", "-1"])
    with pytest.raises(SystemExit, match="not found"):
        main([*base, "--thresholds", str(tmp_path / "missing.yaml")])
