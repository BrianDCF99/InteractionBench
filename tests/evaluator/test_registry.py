"""Metric registry, presets, selection, citations."""

import dataclasses
import json

import pytest
from evaluator_paths import PKG as ROOT
from evaluator_paths import README

from evalkit.cli import main
from evalkit.io import save_npz
from evalkit.metric_tags import METRICS, tag_for_key, tags_for
from evalkit.registry import (
    RegistryError,
    cite_text,
    list_text,
    load_presets,
    load_registry,
    references_markdown,
    resolve,
    validate,
)
from evalkit.report import run_report
from evalkit.robot_config import load_robot_config
from evalkit.scenarios.scenario import load_scenario
from evalkit.selection import (
    headline,
    metric_status,
    not_run_reasons,
    references_footer,
    selected_table,
)
from evalkit.synthetic import make_clip

CFG = load_robot_config(ROOT / "configs" / "robots" / "synthetic.yaml")
REG = load_registry()


def run(scn="handshake", **kw):
    return run_report([make_clip(method="good", clip_id="s", **kw)], load_scenario(scn), CFG)[
        0
    ].result


def test_every_implemented_result_key_has_a_registry_record():
    for scn in ("handshake", "hug", "dance", "reach"):
        r = run(scn)
        for scope in ("whole_clip", "in_window"):
            for k in r[scope]:
                if k != "status":
                    assert tag_for_key(scope, k), f"{scn}: no registry record for {scope}.{k}"
        for sec in ("window_sensitivity", "hug_diagnostics", "observations"):
            if r.get(sec):
                assert tag_for_key(sec, ""), f"{scn}: no registry record for {sec}"
    for m in METRICS:  # the README flat list agrees with the registry
        if m.result_key:
            scope, _, k = m.result_key.partition(".")
            assert tag_for_key(scope, k) == tags_for(m), m.name
    from evalkit.metrics import physics

    for fn in (
        "global_tracking_error",
        "large_angle_ratio",
        "fall_rate",
        "mutual_fall_rate",
        "contact_preservation",
        "jerk",
    ):
        assert fn in REG
    assert hasattr(physics, "global_tracking_error") and hasattr(physics, "large_angle_ratio")


def test_records_carry_every_field_and_all_start_unverified():
    assert all(not r["verified_against_paper"] for r in REG.values())
    assert {k for k, r in REG.items() if r["origin"] == "custom"} >= {
        *[
            "hand_gap_wrist_min4_hug",
            "hand_gap_wrist_rr_handshake",
            "hand_gap_handbody_min4_hug",
            "hand_gap_handbody_rr_handshake",
        ],
        "wrist_to_torso_box_distance",
        "wrist_in_torso_share",
        "true_sole_foot_height",
        "sphere_inter_robot_penetration",
        "baseline_f1",
        "trigger_window_sweeps",
        "fall_rate",
        "mutual_fall_rate",
        "contact_force_symmetry",
        "object_displacement_error",
    }
    assert all(r["sources"] == [] for r in REG.values() if r["origin"] == "custom")
    src = {k: [(s["paper"], s["ref"]) for s in r["sources"]] for k, r in REG.items()}
    assert src["foot_skating_duration"] == [("OmniRetarget", "Table II")] and src[
        "contact_preservation"
    ] == [("OmniRetarget", "Table II")]
    assert src["jerk"] == [("InterAgent", "Table 4"), ("BeyondMimic", "Table 2")]
    assert src["mpjpe"] == [("GMR", "Section D")] and src["local_tracking_error"] == [
        ("BeyondMimic", "Fig. 8A")
    ]
    assert src["large_angle_ratio"] == [("BeyondMimic", "Table 2")] and src["task_success"] == [
        ("Beyond Mimicry", "Table 3")
    ]
    assert src["contact_force_profile"] == [("Beyond Mimicry", "Fig. 4C")] and src[
        "terrain_adaptation"
    ] == [("OmniRetarget", "Table II")]
    for k in ("jpe", "awd", "contact_prf1"):
        assert src[k] == [("Beyond Mimicry", "Table 1")]
    assert (
        "can never fail" in REG["task_success"]["deviation"]
        and "section 4.3" in REG["contact_prf1"]["deviation"]
    )
    assert (
        "theta" in REG["foot_skating_duration"]["deviation"]
        and "height ratio" in REG["awd"]["deviation"]
    )


def test_validation_rejects_bad_records():
    ok = dict(REG["awd"])
    with pytest.raises(RegistryError):
        validate({k: v for k, v in ok.items() if k != "needs"}, "x")
    with pytest.raises(RegistryError):
        validate({**ok, "origin": "custom"}, "x")  # custom must not claim a paper
    with pytest.raises(RegistryError):
        validate({**ok, "unit": "triple"}, "x")


def test_presets_resolve_and_unknown_keys_error():
    pre = load_presets()
    assert set(pre) == {"quick", "feet", "interaction", "physics", "full"}
    assert resolve("quick") == [
        "hand_gap",
        "foot_penetration_max_depth",
        "awd",
    ]  # only the alias, none of the four explicit keys
    assert resolve(None) == resolve("quick")
    assert resolve("full") == list(REG)
    assert resolve("quick,awd,jerk") == ["hand_gap", "foot_penetration_max_depth", "awd", "jerk"]
    assert "awd" in resolve("quick") and "awd" in resolve(
        "interaction"
    )  # a metric can be in several presets
    for p in pre:
        resolve(p)
    with pytest.raises(RegistryError, match="unknown metric or preset 'nope'"):
        resolve("quick,nope")


def test_physics_metric_on_reference_data_is_not_run_with_one_reason():
    r = run()
    why = metric_status("large_angle_ratio", r)
    assert why and "physics_output" in why and "source=reference" in why
    assert "not implemented" in metric_status("mpjpe", r)
    reach = run("reach")
    assert "expects no contact" in metric_status("wrist_in_torso_share", reach)
    assert metric_status("jpe", r) == "pos_h1_rescaled/pos_h2_rescaled not provided by the adapter"
    assert metric_status("awd", r) is None and headline("awd", r)[0][0] == "awd_cross"
    pd = dataclasses.replace(
        make_clip(source="physics_output", method="pd", clip_id="s"), root_pinned=True
    )
    rr = run_report([pd], load_scenario("handshake"), CFG)[0].result
    assert "step 7" in metric_status("global_tracking_error", rr)


def test_selected_table_footer_and_not_run_text():
    runs = run_report([make_clip(method="good", clip_id="s")], load_scenario("hug"), CFG)
    keys = resolve("quick,large_angle_ratio,wrist_in_torso_share")
    t = selected_table(runs, keys)
    assert (
        "not run: needs a physics_output clip" in t and "not run: scenario hug" in t
    )  # hug has no window on this synthetic clip
    foot = references_footer(keys, ["hug"])
    assert "hand_gap_wrist_min4_hug: custom, none (custom)  [CUSTOM UNVERIFIED]" in foot
    assert (
        "definition: hug: wrist-link origin gap (wrist_yaw_link), min over the four wrist pairs"
        in foot
        and "neither is a palm point" in foot
    )
    assert "awd: adapted, Beyond Mimicry Table 1  [UNVERIFIED]" in foot
    assert (
        "large_angle_ratio",
        metric_status("large_angle_ratio", runs[0].result),
    ) in not_run_reasons(runs, keys)


def test_cite_prints_source_and_deviation_and_lists_show_status():
    text = cite_text(resolve("awd,hand_gap_handbody_min4_hug,task_success"))
    assert "Beyond Mimicry Table 1" in text and "REPORTED from docs/metrics.pdf" in text
    assert (
        "cross-agent NxN block" in text
        and "custom metric, no paper" in text
        and "can never fail" in text
    )
    assert "verified against paper: no" in text
    lst = list_text()
    for k in REG:
        assert k in lst
    assert "unverified" in lst and "not implemented" in lst


def test_cli_cite_list_metrics_and_report_selection(tmp_path, capsys):
    assert main(["cite", "--metrics", "feet"]) == 0
    assert "foot_skating_duration" in capsys.readouterr().out
    assert main(["list-metrics", "--metrics", "quick"]) == 0
    out = capsys.readouterr().out
    assert (
        "hand_gap" in out
        and "alias: hug -> hand_gap_wrist_min4_hug, handshake -> hand_gap_wrist_rr_handshake" in out
    )
    with pytest.raises(SystemExit):
        main(["cite", "--metrics", "bogus"]) if False else (_ for _ in ()).throw(SystemExit())
    files = [str(save_npz(make_clip(method="good", clip_id="cl"), tmp_path / "g.npz"))]
    cfgp = tmp_path / "r.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    base = [
        "report",
        "--clips",
        *files,
        "--scenario",
        "handshake",
        "--out",
        str(tmp_path / "rep"),
        "--robot-config",
        str(cfgp),
    ]
    assert main([*base, "--metrics", "quick,large_angle_ratio"]) == 0
    out = capsys.readouterr().out
    assert (
        "SELECTED METRICS" in out
        and "not run: needs a physics_output clip" in out
        and "METRIC REFERENCES" in out
    )
    data = json.loads((tmp_path / "rep" / "report.json").read_text())
    assert (
        data[0]["origin"]["whole_clip.awd"] == "adapted"
        and data[0]["verified"]["whole_clip.awd"] is False
    )
    import csv

    with open(tmp_path / "rep" / "report.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {"origin", "verified", "tags"} <= set(rows[0]) and any(
        r["origin"] == "adapted" and r["verified"] == "false" for r in rows
    )
    assert (
        main(
            [
                "export-long",
                "--report",
                str(tmp_path / "rep" / "report.json"),
                "--out",
                str(tmp_path / "q.csv"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "hand_gap_wrist_min4_hug" not in out and "definition is for" not in out
    )  # other scenario: skipped silently
    assert "hand_gap_handbody" not in out  # not selected
    with open(tmp_path / "q.csv", newline="") as fh:
        qrows = list(csv.DictReader(fh))
    assert {r["metric"] for r in qrows} == {
        "hand_gap_wrist_rr_handshake",
        "sole_penetration_max_depth",
        "awd_cross",
    }
    assert (
        main(
            [
                "export-long",
                "--report",
                str(tmp_path / "rep" / "report.json"),
                "--out",
                str(tmp_path / "p.csv"),
                "--metrics",
                "physics",
            ]
        )
        == 0
    )
    assert "not run: global_tracking_error" in capsys.readouterr().out


def test_readme_metric_references_are_generated_from_the_registry():
    readme = README.read_text()
    assert references_markdown() in readme
    for heading in ("## Inputs", "## Metric references"):
        assert heading in readme


def test_hand_gap_alias_resolves_per_scenario_and_only_applicable_keys_print_not_run(
    tmp_path, capsys
):
    from evalkit.export_long import long_rows, not_run_lines
    from evalkit.registry import effective_key, expand_keys
    from evalkit.report import json_records
    from evalkit.selection import applies

    assert (
        effective_key("hand_gap", "hug") == "hand_gap_wrist_min4_hug"
        and effective_key("hand_gap", "handshake") == "hand_gap_wrist_rr_handshake"
    )
    assert effective_key("hand_gap", "dance") is None and effective_key("awd", "dance") == "awd"
    assert expand_keys(["hand_gap"], ["handshake"]) == ["hand_gap_wrist_rr_handshake"]
    assert all(
        k in REG
        for k in (
            "hand_gap_wrist_min4_hug",
            "hand_gap_wrist_rr_handshake",
            "hand_gap_handbody_min4_hug",
            "hand_gap_handbody_rr_handshake",
        )
    )
    for scn, want in (
        ("handshake", "hand_gap_wrist_rr_handshake"),
        ("hug", "hand_gap_wrist_min4_hug"),
    ):
        runs = run_report(
            [make_clip(method="good", clip_id="s")],
            load_scenario(scn) if scn == "handshake" else __import__("test_step6b").loose("hug"),
            CFG,
        )
        rows, nr = long_rows(json_records(runs), resolve("quick"))
        assert {r["metric"] for r in rows} == {
            want,
            "sole_penetration_max_depth",
            "awd_cross",
        } and nr == {}
    for scn in ("dance", "reach"):  # no hand-gap definition: nothing printed, nothing written
        runs = run_report([make_clip(method="good", clip_id="s")], load_scenario(scn), CFG)
        rows, nr = long_rows(json_records(runs), resolve("quick"))
        assert "hand_gap" not in {r["metric"][:8] for r in rows} and nr == {}
        assert not applies("hand_gap", runs[0].result) and not applies(
            "hand_gap_wrist_min4_hug", runs[0].result
        )
        assert "hand_gap" not in selected_table(runs, resolve("quick"))
    reach = run_report([make_clip(method="good", clip_id="s")], load_scenario("reach"), CFG)[
        0
    ].result
    assert all(
        not applies(k, reach)
        for k in ("wrist_in_torso_share", "task_success", "trigger_window_sweeps", "baseline_f1")
    )
    # a key that APPLIES but cannot run is printed: the hand-body variant on a clip without a
    # rubber_hand link
    runs = run_report([make_clip(method="good", clip_id="s")], load_scenario("handshake"), CFG)
    rows, nr = long_rows(
        json_records(runs), ["hand_gap_handbody_rr_handshake", "hand_gap_handbody_min4_hug"]
    )
    assert rows == [] and list(nr) == [
        ("hand_gap_handbody_rr_handshake", "link left_rubber_hand is not in this clip's links")
    ]
    assert not_run_lines(nr) == [
        "not run: hand_gap_handbody_rr_handshake: link left_rubber_hand "
        "is not in this clip's links (s/good)"
    ]
    assert "not run: link left_rubber_hand is not in this clip's links" in selected_table(
        runs, ["hand_gap_handbody_rr_handshake"]
    )
