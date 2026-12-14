"""Tags, flat metric list, clips.yaml defaults, F1 baselines, exclusion sets, hand-to-hand
candidate, tail trim, export-long."""

import csv
import dataclasses
import json
import math

import numpy as np
import pytest
from evaluator_paths import PKG as ROOT
from evaluator_paths import README

from evalkit.adapters.common import AdapterError
from evalkit.cli import main
from evalkit.export_long import LONG_COLUMNS
from evalkit.io import save_npz
from evalkit.metric_tags import DERIVED, METRICS, metrics_markdown, tag_for_key
from evalkit.report import csv_rows, f1_baselines, f1_cell_text, json_records, run_report
from evalkit.robot_config import load_robot_config
from evalkit.scenarios.scenario import load_scenario, scenario_for_clip
from evalkit.selection import metric_status
from evalkit.synthetic import make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
HS = load_scenario("handshake")
GAPKEY = {"hug": "hand_gap_wrist_min4_hug", "handshake": "hand_gap_wrist_rr_handshake"}
SEVEN = (
    "{gap},foot_penetration_max_depth,foot_skating_duration,sphere_inter_robot_penetration,awd,contact_prf1,"
    "wrist_in_torso_share"
)


def runs3():
    return run_report(
        [
            make_clip(method="good", clip_id="s"),
            make_clip(method="never", clip_id="s", robot_gap=(1.2, 1.2, (0, 0))),
            dataclasses.replace(
                make_clip(source="physics_output", method="pd_on", clip_id="s"), root_pinned=True
            ),
        ],
        HS,
        CFG,
    )


def test_registry_tags_are_complete_and_the_readme_table_is_generated_from_it():
    assert {m.stage for m in METRICS} == {"kinematic", "physics"}
    assert all(
        m.unit in ("per_agent", "pair")
        and m.scope in ("whole_clip", "in_window")
        and m.source in ("reference", "physics_output")
        for m in METRICS
    )
    readme = README.read_text()
    assert metrics_markdown() in readme
    assert {
        "contact label",
        "fall rate",
        "mutual fall rate",
        "contact force symmetry",
        "contact preservation",
    } <= {d[0] for d in DERIVED} | {"contact preservation"}


def test_every_result_key_has_a_tag_and_report_json_keeps_every_key_and_adds_tags():
    runs = runs3()
    for r in runs:
        for scope in ("whole_clip", "in_window"):
            for k in r.result[scope]:
                assert tag_for_key(scope, k), f"untagged {scope}.{k}"
    rec = json_records(runs)[0]
    # the schema stamp is the only addition, first in every record (evalkit.schemas)
    assert list(rec)[:2] == ["schema", "schema_version"]
    assert (rec["schema"], rec["schema_version"]) == ("interaction-eval.report.v1", 1)
    assert set(rec) == {
        "schema",
        "schema_version",
        "clip_id",
        "variant",
        "keypoint_profile",
        "result",
        "tags",
        "origin",
        "verified",
    }
    assert rec["tags"]["whole_clip.awd"] == {
        "stage": "kinematic",
        "unit": "pair",
        "scope": "whole_clip",
        "source": "reference",
    }
    assert rec["tags"]["whole_clip.foot_skating"]["unit"] == "per_agent"
    rows = csv_rows(runs)
    assert all(set(r) >= {"unit", "tags"} for r in rows)
    assert any(
        r["metric"] == "f1.tau_0.35.f1"
        and r["tags"] == "stage=kinematic;unit=pair;scope=whole_clip;source=reference"
        for r in rows
    )


def test_f1_baselines_and_cell_text():
    f = {"f1": 0.5, "n_contact_frames": 40, "n_frames": 120, "degenerate": False}
    b = f1_baselines(f)
    assert (
        b["always_touching"] == pytest.approx(2 * 40 / 160)
        and b["always_apart"] == 0.0
        and b["f1_minus_best"] == pytest.approx(0.0)
    )
    assert "[AT 0.50 / AA 0.00 / d +0.00]" in f1_cell_text(f)
    assert math.isnan(
        f1_baselines({"f1": float("nan"), "n_contact_frames": 0, "n_frames": 9})["best"]
    )


def test_clips_yaml_defaults_and_overrides(tmp_path):
    for cid, name in (("1137", "hug"), ("377", "handshake"), ("2367", "dance"), ("1000", "reach")):
        assert scenario_for_clip(cid)[0].name == name
    y = tmp_path / "c.yaml"
    y.write_text("clips:\n  '5': {scenario: hug, trigger: {tau_m: 0.1, k_frames: 7}}\n")
    s, origin = scenario_for_clip(5, y)
    assert (s.tau_m, s.k_frames, s.k_end_frames) == (0.1, 7, 7) and "tau_m" in origin
    with pytest.raises(ValueError):
        scenario_for_clip("nope", y)


def test_cli_run_picks_the_scenario_from_clips_yaml(tmp_path, capsys):
    p = save_npz(make_clip(clip_id="377", method="m"), tmp_path / "c.npz")
    cfgp = tmp_path / "r.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    assert (
        main(["run", "--clip", str(p), "--out", str(tmp_path / "o"), "--robot-config", str(cfgp)])
        == 0
    )
    assert "clip 377 -> handshake" in capsys.readouterr().out


def test_hand_to_hand_candidate_sweep_and_window_times():
    r = run_report([make_clip(method="good", clip_id="s")], load_scenario("hug"), CFG)[0].result
    hd = r["hug_diagnostics"]
    g = hd["sweep"]["hand_to_hand_min4"]
    assert {x["tau_m"] for x in g} == {0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2} and {
        x["k_frames"] for x in g
    } == {3, 5, 10}
    assert all("start_s" in x and "series_closest_t_s" in x for x in g)
    cands = [t for t in hd["triggers"] if t["name"].startswith("candidate: hand-to-hand")]
    assert len(cands) == 3 and all("window_closest_t_s" in t for t in cands)
    assert hd["triggers"][0]["name"].startswith("current")  # headline trigger unchanged
    assert "robot_closest_whole_clip" in hd["hand_to_hand"]["whole_clip_and_closest"]


def test_two_exclusion_sets_and_hand_head_hand_hand_stay_counted():
    r = run_report([make_clip(method="good", clip_id="s")], load_scenario("hug"), CFG)[0].result[
        "whole_clip"
    ]
    es = r["inter_robot_penetration_exclusion_sets"]
    assert es["set2"]["n_excluded_link_pairs"] >= es["set1"]["n_excluded_link_pairs"]
    assert set(map(tuple, es["set1"]["excluded_pairs"])) <= set(
        map(tuple, es["set2"]["excluded_pairs"])
    )
    for _k, v in es["always_counted"].items():
        if v:
            assert v["counted"] and not v["any_pair_in_an_exclusion_set"]
    # the existing headline key is unchanged and equals set 1
    assert (
        r["inter_robot_penetration"]["inter_robot_penetration_max_depth_cm"]
        == es["set1"]["inter_robot_penetration_max_depth_cm"]
    )


@pytest.mark.parametrize("scenario,n_metrics", [("hug", 7), ("handshake", 6)])
def test_export_long_values_equal_report_json(tmp_path, scenario, n_metrics):
    files = [
        str(save_npz(c, tmp_path / f"{c.method}.npz"))
        for c in (
            make_clip(method="good", clip_id="cl"),
            make_clip(method="never", clip_id="cl", robot_gap=(1.2, 1.2, (0, 0))),
            dataclasses.replace(
                make_clip(source="physics_output", method="pd_on", clip_id="cl"), root_pinned=True
            ),
        )
    ]
    cfgp = tmp_path / "r.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    if (
        scenario == "hug"
    ):  # the synthetic clip never gets within the stock hug tau: loosen it so a window exists
        import yaml

        d = yaml.safe_load((ROOT / "scenarios" / "hug.yaml").read_text())
        d["trigger"]["tau_m"] = 3.0
        scenario = str(tmp_path / "hug_loose.yaml")
        (tmp_path / "hug_loose.yaml").write_text(yaml.safe_dump(d))
        scenario_name = "hug"
    else:
        scenario_name = scenario
    assert (
        main(
            [
                "report",
                "--clips",
                *files,
                "--scenario",
                scenario,
                "--out",
                str(tmp_path / "rep"),
                "--robot-config",
                str(cfgp),
                "--no-plots",
            ]
        )
        == 0
    )
    out = tmp_path / "metrics_long.csv"
    assert (
        main(
            [
                "export-long",
                "--report",
                str(tmp_path / "rep" / "report.json"),
                "--out",
                str(out),
                "--metrics",
                SEVEN.format(gap=GAPKEY[scenario_name]),
            ]
        )
        == 0
    )
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == LONG_COLUMNS
    recs = {
        (r["clip_id"], r["variant"]): r["result"]
        for r in json.loads((tmp_path / "rep" / "report.json").read_text())
        if r["keypoint_profile"] == "anatomical"
    }
    by = {(r["clip"], r["variant"], r["metric"]): r for r in rows}
    assert {r["stage"] for r in rows} == {"kinematic", "pd_pinned_root"}
    assert {r["stage"] for r in rows if "pd_pinned_root" in r["variant"]} == {"pd_pinned_root"}
    for (cid, var), res in recs.items():
        w, iw = res["whole_clip"], res["in_window"]
        want = {
            "awd_cross": w["awd"]["awd_cross_m"],
            "contact_f1_0.35": w["f1"]["tau_0.35"]["f1"],
            **(
                {"wrist_in_torso_share": iw["wrist_in_torso"]["robot"]["share_any_wrist"]}
                if scenario_name == "hug"
                else {}
            ),
            "inter_robot_penetration_max_depth": w["inter_robot_penetration"][
                "inter_robot_penetration_max_depth_cm"
            ],
            "sole_penetration_max_depth": max(
                w["foot_floor_penetration"][k]["headline_true_sole"]["max_depth_cm"]
                for k in ("robot1", "robot2")
            ),
            "skating_duration_pdf": max(
                w["foot_skating"][k]["primary_pdf_definition"]["skating_duration_frac"]
                for k in ("robot1", "robot2")
            ),
            GAPKEY[scenario_name]: res["hand_gap_definitions"]["wrist_link"]["in_window"][
                "robot_mean_m"
            ]
            * 100.0,
        }
        # the wrist-link definition agrees with the older hug hand-to-hand block / the handshake
        # scenario gap
        old = (
            res["hug_diagnostics"]["hand_to_hand"]["whole_clip_and_closest"]["in_window"][
                "robot_mean_m"
            ]
            if scenario_name == "hug"
            else iw["hand_gap"]["in_window"]["robot_mean_m"]
        )
        assert res["hand_gap_definitions"]["wrist_link"]["in_window"][
            "robot_mean_m"
        ] == pytest.approx(old)
        for m, v in want.items():
            got = by[(cid, var, m)]
            assert (got["value"] == "") == (v is None or math.isnan(v))
            if got["value"] != "":
                assert float(got["value"]) == pytest.approx(v, rel=1e-12)
        f = w["f1"]["tau_0.35"]
        assert by[(cid, var, "contact_f1_0.35")]["degenerate"] == str(int(f["degenerate"]))
        assert by[(cid, var, "awd_cross")]["source"] == res["meta"]["source"]
    assert len(rows) == n_metrics * len(recs)


def test_trim_human_tail_is_opt_in_and_recorded(tmp_path):
    import inspect

    from evalkit.adapters import runs as R

    assert inspect.signature(R.convert_run).parameters["trim_human_tail"].default == 0


def clip_with_rubber_hands(offset=(0.05, 0.05, 0.05)):
    c = make_clip(method="good", clip_id="s")
    names = list(c.link_names)
    add = {}
    for side in ("left", "right"):
        add[f"{side}_rubber_hand"] = names.index(f"{side}_wrist")

    def ext(pos, o):
        return np.concatenate(
            [pos, np.stack([pos[:, i] + np.array(o) for i in add.values()], axis=1)], axis=1
        )

    return dataclasses.replace(
        c,
        link_names=tuple(names + list(add)),
        pos_r1=ext(c.pos_r1, offset),
        pos_r2=ext(c.pos_r2, (0.0, 0.0, 0.0)),
    )


def loose(name):
    import yaml

    d = yaml.safe_load((ROOT / "scenarios" / f"{name}.yaml").read_text())
    d["trigger"]["tau_m"] = 3.0
    from evalkit.scenarios.scenario import scenario_from_dict

    return scenario_from_dict(d)


@pytest.mark.parametrize("name", ["hug", "handshake"])
def test_hand_gap_definitions_wrist_vs_hand_body_and_pdf_secondary(name):
    c = clip_with_rubber_hands()
    r = run_report([c], loose(name), CFG)[0].result["hand_gap_definitions"]
    assert (
        r["scenario"] == name
        and "NEITHER definition is a palm point" in r["note"]
        and "0.0415" in r["note"]
    )
    assert r["wrist_link"]["links"] == {
        "left": "left_wrist",
        "right": "right_wrist",
    }  # synthetic names; G1: *_wrist_yaw_link
    assert r["hand_body"]["links"] == {"left": "left_rubber_hand", "right": "right_rubber_hand"}
    assert r["pdf_wrist_secondary"]["label"].startswith("SECONDARY, PDF wrist definition")
    names = list(c.link_names)
    pairs = (
        [("left", "left"), ("left", "right"), ("right", "left"), ("right", "right")]
        if name == "hug"
        else [("right", "right")]
    )

    def ix(ln):
        return names.index(ln)

    want_body = np.min(
        [
            np.linalg.norm(
                c.pos_r1[:, ix(f"{a}_rubber_hand")] - c.pos_r2[:, ix(f"{b}_rubber_hand")], axis=-1
            )
            for a, b in pairs
        ],
        axis=0,
    )
    assert r["hand_body"]["in_window"]["robot_mean_m"] == pytest.approx(float(want_body.mean()))
    assert r["hand_body"]["robot_closest_whole_clip"]["gap_m"] == pytest.approx(
        float(want_body.min())
    )
    # a hand body offset on robot 1 only changes the hand-body gap but not the wrist-link gap
    assert r["hand_body"]["in_window"]["robot_mean_m"] != pytest.approx(
        r["wrist_link"]["in_window"]["robot_mean_m"]
    )
    assert (
        run_report([make_clip(method="good", clip_id="s")], load_scenario("dance"), CFG)[0].result[
            "hand_gap_definitions"
        ]
        is None
    )


def test_hand_body_not_run_without_the_link_and_export_names_each_definition(tmp_path, capsys):
    from evalkit.export_long import long_rows
    from evalkit.report import json_records

    runs = run_report([clip_with_rubber_hands()], loose("hug"), CFG)
    keys = [
        "hand_gap_wrist_min4_hug",
        "hand_gap_handbody_min4_hug",
        "hand_gap_wrist_rr_handshake",
        "hand_gap_handbody_rr_handshake",
    ]
    rows, not_run = long_rows(json_records(runs), keys)
    assert {r["metric"] for r in rows} == {
        "hand_gap_wrist_min4_hug",
        "hand_gap_handbody_min4_hug",
    }  # one key per definition and scenario
    assert not_run == {}  # the handshake keys do not apply to a hug clip: silent
    plain = run_report([make_clip(method="good", clip_id="s")], loose("hug"), CFG)
    assert "not in this clip's links" in metric_status(
        "hand_gap_handbody_min4_hug", plain[0].result
    )
    from evalkit.selection import footer_one_line

    assert "rubber_hand" in footer_one_line(
        ["hand_gap_handbody_min4_hug"]
    ) and "min over the four wrist pairs" in footer_one_line(["hand_gap_handbody_min4_hug"])
    assert "right wrist to right wrist" in footer_one_line(["hand_gap_wrist_rr_handshake"])


def test_chart_footer_names_the_hand_gap_definition(tmp_path):
    from evalkit.plots import make_all_plots

    runs = run_report([clip_with_rubber_hands()], loose("hug"), CFG)
    seen = {}
    import evalkit.plots as pl

    orig = pl._footer
    pl._footer = lambda fig, rs, theme: (
        seen.setdefault("t", pl._REFS_FOOTER),
        orig(fig, rs, theme),
    )[1]
    try:
        written = make_all_plots(runs, tmp_path, metrics=["hand_gap_handbody_min4_hug"])
    finally:
        pl._footer = orig
    assert any(p.name == "grouped_bars.png" for p in written)
    assert "hand-body origin gap (rubber_hand)" in seen["t"] or "hand-body origin" in seen["t"]


def test_trim_human_tail_fails_loudly_beyond_n_and_prints_the_check(tmp_path, mjcf):
    import json as _json

    from test_adapters import convert

    c = convert(
        tmp_path, mjcf, human_frames=12, trim_human_tail=1
    )  # robot 11, human 12: difference 1 <= 1
    fc = _json.loads(c.provenance)["frame_check"]
    assert (
        fc["difference_human_minus_robot"] == 1
        and fc["result"].startswith("OK")
        and _json.loads(c.provenance)["human_tail_trimmed_frames"] == 1
    )
    with pytest.raises(AdapterError, match=r"frame check FAILED.*difference 3"):
        convert(tmp_path / "b", mjcf, human_frames=14, trim_human_tail=1)  # more than N
    with pytest.raises(AdapterError, match=r"frame check FAILED.*difference -1"):
        convert(
            tmp_path / "c", mjcf, human_frames=10, trim_human_tail=1
        )  # robot longer than human: never trimmed
    with pytest.raises(AdapterError, match="not trimming"):
        convert(tmp_path / "d", mjcf, human_frames=12)  # default 0
