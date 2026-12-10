import dataclasses
import json

import pytest
from evaluator_paths import PKG as ROOT
from evaluator_paths import README, REPO

from evalkit.cli import main
from evalkit.io import save_npz
from evalkit.site import CTYPES
from evalkit.synthetic import make_clip


@pytest.fixture
def built(tmp_path):
    npz = tmp_path / "npz"
    npz.mkdir()
    clips = [
        make_clip(method="good", clip_id="cl"),
        make_clip(method="never", clip_id="cl", robot_gap=(1.2, 1.2, (0, 0))),
        dataclasses.replace(
            make_clip(source="physics_output", method="pd_on", clip_id="cl"), root_pinned=True
        ),
    ]
    files = [str(save_npz(c, npz / f"cl_{c.method}.npz")) for c in clips]
    cfgp = tmp_path / "r.yaml"
    cfgp.write_text((ROOT / "configs" / "robots" / "synthetic.yaml").read_text())
    assert (
        main(
            [
                "report",
                "--clips",
                *files,
                "--scenario",
                "handshake",
                "--out",
                str(tmp_path / "rep"),
                "--robot-config",
                str(cfgp),
                "--no-plots",
            ]
        )
        == 0
    )
    return tmp_path, cfgp


def export(tmp_path, cfgp, videos=None, vcfg=None, index=None, extra=()):
    out = tmp_path / "site"
    argv = [
        "export-site",
        "--reports",
        str(tmp_path / "rep"),
        "--out",
        str(out),
        "--npz-dir",
        str(tmp_path / "npz"),
        "--robot-config",
        str(cfgp),
        "--videos-config",
        str(vcfg or tmp_path / "none.yaml"),
        *extra,
    ]
    if videos:
        argv += ["--videos", str(videos)]
    if index:
        argv += ["--index", str(index)]
    assert main(argv) == 0
    return out, json.loads((out / "manifest.json").read_text())


def test_manifest_values_equal_report_json_and_not_run_metrics_are_absent(built, capsys):
    tmp, cfgp = built
    out, m = export(tmp, cfgp)
    rep = {
        (r["clip_id"], r["variant"]): r["result"]
        for r in json.loads((tmp / "rep" / "report.json").read_text())
        if r["keypoint_profile"] == "anatomical"
    }
    clip = m["clips"]["cl"]
    assert {r["id"] for r in clip["runs"]} == {
        "good/kinematic",
        "never/kinematic",
        "pd_on/pd_pinned_root",
    }
    by = {(v["run"], v["metric"]): v for v in clip["values"]}
    for (_cid, var), res in rep.items():
        rid = f"{res['meta']['method']}/" + (
            "pd_pinned_root" if "pd_pinned_root" in var else "kinematic"
        )
        w = res["whole_clip"]
        assert by[(rid, "awd_cross")]["value"] == w["awd"]["awd_cross_m"]
        f = w["f1"]["tau_0.35"]
        got = by[(rid, "contact_f1_0.35")]
        assert (got["value"] is None and f["f1"] is None) or got["value"] == f["f1"]
        assert got["degenerate"] == int(f["degenerate"])
        assert (
            by[(rid, "inter_robot_penetration_max_depth")]["value"]
            == w["inter_robot_penetration"]["inter_robot_penetration_max_depth_cm"]
        )
    names = {v["metric"] for v in clip["values"]}
    assert not names & {"large_angle_ratio", "global_tracking_error", "mpjpe"}  # physics: not run
    assert not names & {
        "hand_gap_wrist_min4_hug",
        "hand_gap_handbody_rr_handshake",
        "jpe",
    }  # wrong scenario / link absent / skipped
    assert names <= set(m["registry"]) and all(
        m["registry"][n]["origin"] and "verified" in m["registry"][n] for n in names
    )
    assert "not run:" in capsys.readouterr().out
    assert (
        set(m["presets"]) == {"quick", "feet", "interaction", "physics", "full"}
        and "humanoid" not in json.dumps(m).lower()
    )


def test_array_lengths_equal_frames_and_definitions_are_stated(built):
    tmp, cfgp = built
    _, m = export(tmp, cfgp)
    clip = m["clips"]["cl"]
    assert (
        clip["frames"] == 120
        and "right wrist <-> right wrist" in clip["gap_definition"]
        and "not a palm point" in clip["gap_definition"]
    )
    assert "tau 0.35" in clip["contact_definition"]
    assert set(clip["human"]) == {"gap_cm", "contact"} and all(
        len(v) == clip["frames"] for v in clip["human"].values()
    )
    for r in clip["runs"]:
        fr = r["frames"]
        assert set(fr) == {"gap_cm", "contact", "ctype", "overlap_cm"} and all(
            len(v) == r["n_frames"] for v in fr.values()
        )
        assert (
            set(fr["ctype"]) <= set(CTYPES)
            and min(fr["overlap_cm"]) >= 0
            and set(fr["contact"]) <= {0, 1}
        )
    never = next(r for r in clip["runs"] if r["id"] == "never/kinematic")
    assert (
        sum(never["frames"]["contact"]) == 0 and min(never["frames"]["gap_cm"]) > 100
    )  # gap 1.2 m


def test_videos_only_via_config_and_nothing_raw_is_copied(built, capsys, tmp_path):
    tmp, cfgp = built
    vids = tmp / "vids"
    vids.mkdir()
    (vids / "a.mp4").write_bytes(b"x")
    (vids / "good_by_name.mp4").write_bytes(
        b"y"
    )  # a file that merely LOOKS like a match: must not be used
    vcfg = tmp / "videos.yaml"
    vcfg.write_text("videos:\n  cl:\n    good/kinematic: a.mp4\n")
    out, m = export(tmp, cfgp, videos=vids, vcfg=vcfg)
    v = {r["id"]: r["video"] for r in m["clips"]["cl"]["runs"]}
    assert (
        v["good/kinematic"] == "videos/cl/good_kinematic.mp4"
        and (out / v["good/kinematic"]).read_bytes() == b"x"
    )
    assert v["never/kinematic"] is None and v["pd_on/pd_pinned_root"] is None
    text = capsys.readouterr().out
    assert "no video: cl never/kinematic" in text and "no video: cl good/kinematic" not in text
    assert not [p for p in out.rglob("*") if p.suffix in (".npz", ".pkl")]
    bad = tmp / "bad.yaml"
    bad.write_text("videos:\n  cl:\n    good/kinematic: ../npz/cl_good.npz\n")
    with pytest.raises(SystemExit, match="only"):
        export(tmp, cfgp, videos=vids, vcfg=bad)


def test_index_html_is_copied_and_site_is_gitignored(built, capsys):
    tmp, cfgp = built
    idx = tmp / "index.html"
    idx.write_text("<html>mine</html>")
    out, _ = export(tmp, cfgp, index=idx)
    assert (out / "index.html").read_text() == "<html>mine</html>"
    assert "site/" in (REPO / ".gitignore").read_text().splitlines()
    assert "licence" in README.read_text().lower() or "license" in README.read_text().lower()
