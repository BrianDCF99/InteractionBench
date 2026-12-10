import json

import numpy as np
import pytest
import yaml
from test_cli import CFG

from evalkit.cli import main
from evalkit.runner import run_clip
from evalkit.scenarios.builder import (
    load_spec,
    render,
    scenario_yaml,
    sentence,
    tokens,
    validate_choices,
)
from evalkit.scenarios.scenario import (
    PairSeries,
    evaluate_success,
    load_scenario,
    scenario_from_dict,
)
from evalkit.scenarios.windows import distance_duration_success, hug_success
from evalkit.synthetic import make_clip


def mask(T, a=0, b=None):
    m = np.zeros(T, dtype=bool)
    m[a : b if b is not None else T] = True
    return m


# ---- the pure rule
# --------------------------------------------------------------------------------------------------


def test_needs_consecutive_frames_not_total_frames():
    d = np.full(30, 1.0)
    d[[3, 5, 7, 9, 11]] = 0.1  # 5 frames in total, never 2 in a row
    r = distance_duration_success([d[None]], mask(30), 0.3, 3)
    assert not r["success"] and r["longest_run_frames"] == 1
    d[10:13] = 0.1  # now frames 9-12 are a run of 4
    r = distance_duration_success([d[None]], mask(30), 0.3, 4)
    assert (
        r["success"]
        and r["longest_run_frames"] == 4
        and r["qualifying_runs"] == [{"start": 9, "end": 13}]
    )


def test_window_mask_cuts_runs_and_threshold_is_strict():
    d = np.full(30, 0.1)
    assert distance_duration_success([d[None]], mask(30, 10, 14), 0.3, 5)["longest_run_frames"] == 4
    assert distance_duration_success([d[None]], mask(30, 10, 15), 0.3, 5)["success"]
    assert not distance_duration_success([np.full((1, 30), 0.3)], mask(30), 0.3, 1)[
        "success"
    ]  # d < dist, not <=
    assert not distance_duration_success([np.full((1, 30), np.nan)], mask(30), 0.3, 1)["success"]


def test_any_all_pairs_and_agents():
    near, far = np.full(20, 0.1), np.full(20, 1.0)
    a1 = np.stack([near, far])  # agent 1: one pair near, one far
    a2 = np.stack([near, near])

    def f(ags, pairs, agents):
        return distance_duration_success(ags, mask(20), 0.3, 5, pairs, agents)["success"]

    assert f([a1], "any", "any") and not f([a1], "all", "any")
    assert f([a1, a2], "any", "all") and not f([a1, a2], "all", "all")
    assert f([a1, a2], "all", "any") and not f([a1], "all", "any")  # agent 2 has every pair near
    with pytest.raises(ValueError):
        distance_duration_success([a1], mask(20), 0.3, 5, "both", "any")
    with pytest.raises(ValueError):
        distance_duration_success([a1], mask(20), 0.3, 0)


def test_hug_rule_unchanged_by_the_new_function():
    wd = np.full((2, 2, 20), 0.1)
    assert hug_success(wd, mask(20), 0.45, 3)["success"]


# ---- through Scenario / evaluate_success
# --------------------------------------------------------------------------------------------------


def scn(**succ):
    return scenario_from_dict(
        {
            "name": "t",
            "contact_pairs": [{"a": "right_wrist", "b": "right_wrist", "symmetric": True}],
            "trigger": {"tau_m": 0.35, "k_frames": 5},
            "phases": {"hold_trim_frac": 0.2},
            "success": {"type": "distance_duration", "dist_m": 0.2, "min_frames": 5, **succ},
            "metric_scope": {"whole_clip": [], "in_window": ["success"]},
        }
    )


def test_scenario_validation_of_distance_duration():
    assert scn().success["type"] == "distance_duration"
    for bad in (
        {"dist_m": -1},
        {"min_frames": 0},
        {"min_frames": 2.5},
        {"pairs": "both"},
        {"agents": "both"},
    ):
        with pytest.raises(ValueError):
            scn(**bad)
    d = {
        "name": "t",
        "contact_pairs": [{"a": "right_wrist", "b": "right_wrist"}],
        "trigger": {"tau_m": 0.3, "k_frames": 2},
        "phases": {"hold_trim_frac": 0.2},
        "success": {"type": "distance_duration", "dist_m": 0.2, "min_frames": 3, "agents": "all"},
        "metric_scope": {"whole_clip": [], "in_window": []},
    }
    with pytest.raises(ValueError, match="symmetric"):
        scenario_from_dict(d)
    d["contact_pairs"] = []
    d["success"]["agents"] = "any"
    with pytest.raises(ValueError, match="contact pair"):
        scenario_from_dict(d)


def test_evaluate_success_groups_series_by_agent():
    s = scn(agents="all")
    near, far = np.full(20, 0.1), np.full(20, 1.0)
    both = [
        PairSeries(1, "right_wrist", "right_wrist", near),
        PairSeries(2, "right_wrist", "right_wrist", near),
    ]
    one = [
        PairSeries(1, "right_wrist", "right_wrist", near),
        PairSeries(2, "right_wrist", "right_wrist", far),
    ]
    assert evaluate_success(s, both, mask(20))["success"] is True
    assert evaluate_success(s, one, mask(20))["success"] is False
    assert evaluate_success(scn(agents="any"), one, mask(20))["type"] == "distance_duration"


def test_runner_reports_distance_duration_and_leaves_builtin_types_alone(tmp_path):
    clip = make_clip(T=120, contact_frames=(40, 80))
    ours = run_clip(clip, scn(dist_m=0.3, min_frames=10), CFG)
    s = ours["in_window"]["success"]["distance_duration"]
    assert s["success"] and s["longest_run_frames"] == 40 and s["min_frames"] == 10
    hs = run_clip(clip, load_scenario("handshake"), CFG)
    assert set(hs["in_window"]["success"]) == {"distance_std", "position_std"}


# ---- builder: one definition -> YAML text, sentence, CLI
# --------------------------------------------------------------------------------------------------


def choices(**kw):
    c = {
        "name": "my_scn",
        "interaction": "custom",
        "contact_pair": "right_wrist_to_right_wrist",
        "trigger_cm": 35,
        "trigger_min_frames": 5,
        "success": {"cm": 20, "min_frames": 5, "pairs": "any", "agents": "any"},
    }
    c.update(kw)
    return c


@pytest.mark.parametrize("inter", ["hug", "handshake", "dance", "custom"])
@pytest.mark.parametrize(
    "pair", ["right_wrist_to_right_wrist", "either_wrist", "wrist_to_partner_torso"]
)
@pytest.mark.parametrize("agents", ["any", "all"])
def test_every_template_combination_loads_as_a_scenario(inter, pair, agents):
    text = scenario_yaml(
        choices(
            interaction=inter,
            contact_pair=pair,
            success={"cm": 25, "min_frames": 4, "pairs": "all", "agents": agents},
            forbidden_pairs=["either_wrist"],
        )
    )
    d = yaml.safe_load(text)
    s = scenario_from_dict(d)
    assert s.tuned is False and s.success == {
        "type": "distance_duration",
        "dist_m": 0.25,
        "min_frames": 4,
        "pairs": "all",
        "agents": agents,
    }
    assert (s.tau_m, s.k_frames) == (0.35, 5) and len(s.forbidden_pairs) == 3
    assert ("torso_box" in d) == (pair == "wrist_to_partner_torso")


def test_reach_and_no_success_variants():
    r = yaml.safe_load(
        scenario_yaml(
            choices(interaction="reach", success=None, forbidden_cm=15, contact_pair="either_wrist")
        )
    )
    s = scenario_from_dict(r)
    assert (
        s.expect_contact is False
        and s.contact_pairs == ()
        and s.forbidden_tau_m == 0.15
        and len(s.forbidden_pairs) == 3
    )
    n = scenario_from_dict(yaml.safe_load(scenario_yaml(choices(success=None))))
    assert n.success == {"type": "none"}
    with pytest.raises(ValueError, match="reach has no success"):
        validate_choices(choices(interaction="reach", forbidden_cm=20))


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "Bad Name"},
        {"interaction": "wave"},
        {"contact_pair": "knee"},
        {"trigger_cm": 0},
        {"trigger_cm": True},
        {"trigger_min_frames": 2.5},
        {"trigger_min_frames": 0},
        {"success": {"cm": 500, "min_frames": 5}},
        {"success": {"cm": 20, "min_frames": 5, "agents": "both"}},
        {"forbidden_pairs": ["knee"]},
    ],
)
def test_bad_choices_are_refused(bad):
    with pytest.raises(ValueError):
        scenario_yaml(choices(**bad))


def test_agents_all_with_a_single_agent_pair_is_a_clean_error_from_the_loader():
    spec = load_spec()
    spec["pairs"]["right_wrist_to_right_wrist"]["yaml"] = ["  - {a: right_wrist, b: right_wrist}"]
    text = render(
        spec["yaml_template"],
        tokens(
            validate_choices(choices(success={"cm": 20, "min_frames": 5, "agents": "all"}), spec),
            spec,
        ),
    )
    with pytest.raises(ValueError, match="symmetric"):
        scenario_from_dict(yaml.safe_load(text))


def test_sentence_states_the_numbers_and_the_window():
    s = sentence(choices(success={"cm": 20, "min_frames": 6, "pairs": "any", "agents": "all"}))
    assert (
        "within 20 cm" in s
        and "at least 6 consecutive frames (0.20 s at 30 fps)" in s
        and "both people" in s
    )
    assert "while the interaction is happening" in s and "under 35 cm" in s
    assert "No success rule" in sentence(choices(success=None))
    assert "expects NO contact" in sentence(
        choices(interaction="reach", success=None, forbidden_cm=20)
    )


def test_cli_new_scenario_writes_validates_and_does_not_overwrite(tmp_path, capsys):
    cj, out = tmp_path / "c.json", tmp_path / "s.yaml"
    cj.write_text(json.dumps(choices()))
    assert main(["new-scenario", "--from", str(cj), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert (
        out.read_text() == scenario_yaml(choices())
        and f"check-scenarios --clips 377,1137 --scenario {out}" in text
    )
    assert main(["new-scenario", "--from", str(cj), "--out", str(out)]) == 2  # exists
    cj.write_text(json.dumps(choices(trigger_cm=-5)))
    assert main(["new-scenario", "--from", str(cj), "--out", str(tmp_path / "x.yaml")]) == 2
    assert not (tmp_path / "x.yaml").exists()


def test_check_scenarios_accepts_a_generated_yaml(tmp_path, capsys):
    from evalkit.io import save_npz
    from evalkit.scenario_check import check_clip

    npz = save_npz(
        make_clip(clip_id="9", method="omni", T=120, contact_frames=(40, 80)),
        tmp_path / "9_omni.npz",
    )
    y = tmp_path / "s.yaml"
    y.write_text(scenario_yaml(choices(success={"cm": 30, "min_frames": 10})))
    r = check_clip("9", npz, scenario=str(y))
    assert (
        r["scenario"] == "my_scn"
        and r["success"]["type"] == "distance_duration"
        and r["success"]["success"] is True
    )
    assert r["windows"][0]["start"] == 40 and r["flags"] == []
