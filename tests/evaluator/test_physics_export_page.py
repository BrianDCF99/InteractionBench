"""The Results tab of a page with physics runs (Brian's build: demo.js with DEMO.physics): export
works when only physics viewers are chosen, the physics
numbers go to their own file with the run and controller ids, and no kinematic value is written for
a physics viewer. Same DOM stand-ins as the other
page tests (test_apply.STUB2); the physics blocks are real ones, computed by evalkit.ib_physics
from the made-up outcomes of test_ib_physics."""

import csv
import io
import json
import re
import subprocess
import zipfile

import pytest
import yaml
from test_apply import STUB2
from test_metrics_page import needs_node, page_js

from evalkit.tools import build_demo as BD
from evalkit.tools import build_metrics_page as B


@pytest.fixture(scope="module")
def blocks(tmp_path_factory):
    """{controller: physics block}: pd with effort receipts and one robot falling; yahmp from a
    simulation that declares effort_receipts: none."""
    from test_adapters import CFG
    from test_ib_adapter import MODEL, write_fixture
    from test_ib_physics import CAPS, kin_result, write_outcome

    from evalkit import ib_physics as IP
    from evalkit.adapters.ib import convert_reference
    from evalkit.scenarios.scenario import load_scenario

    tmp = tmp_path_factory.mktemp("phys")
    d = write_fixture(tmp)
    ref = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    pd = write_outcome(tmp / "pd", d)
    ya = write_outcome(
        tmp / "yahmp",
        d,
        fall_s=99.0,
        caps={**CAPS, "effort_receipts": "none"},
        efforts=lambda t, a: None,
        edit=lambda m: (
            m["setup"].update(controller={"name": "yahmp", "settings": {}}),
            m.update(run_id="r2"),
        ),
    )
    scn = load_scenario("handshake")
    return {
        c: json.loads(json.dumps(IP.physics_block(ref, o, d / MODEL, CFG, scn, kin_result())))
        for c, o in (("pd", pd), ("yahmp", ya))
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("results", []),
        ("results", {}),
        ("results", {"distance_std": {"success": "true"}}),
        ("height_ratio_robot_over_human", 0),
        ("window_frames", -1),
    ],
)
def test_saved_physics_success_is_validated_before_the_page_reads_it(blocks, field, value):
    from copy import deepcopy

    from interactionbench.evaluation.webui import physics_problem

    block = deepcopy(blocks["pd"])
    assert physics_problem(block) is None
    block["interaction"]["success"]["physics"][field] = value
    assert "success" in physics_problem(block)


def demo(blocks, defaults):
    cfg = yaml.safe_load(BD.MANIFEST.read_text(encoding="utf-8"))
    names = {
        "gmr": "Brian GMR, kinematic",
        "gmr_physics_pd": "Brian GMR, physics PD",
        "gmr_physics_yahmp": "Brian GMR, physics YAHMP",
    }
    return {
        **{k: cfg[k] for k in ("source", "hold_frames", "success_cm", "lines", "not_in_demo")},
        "clips": {"handshake": {"clip": "377", "report": "x"}},
        "frames": {},
        "overlay": {},
        "viewer": {
            "methods": ["gmr", "omni"],
            "modes": ["kinematic", "pd", "yahmp"],
            "defaults": defaults,
            "count": len(defaults),
            "method_label": "Retargeting",
            "mode_label": "Physics",
            "method_names": {"gmr": "GMR", "omni": "OmniRetarget"},
            "mode_names": {"kinematic": "None (kinematic)", "pd": "PD", "yahmp": "YAHMP"},
            "names": names,
            "colors": {},
            "chartLeft": 150,
        },
        "choices": {
            "377": {
                "gmr": {"kinematic": None, "pd": None, "yahmp": None},
                "omni": {"kinematic": None, "pd": "no PD run", "yahmp": "no YAHMP run"},
            }
        },
        "labels": names,
        "physics": {"377": {"gmr": blocks}},
        "footer": "test build",
        "viewer3d": {
            "replays": {"377": {"gmr": {m: f"377_gmr_{m}" for m in ("kinematic", "pd", "yahmp")}}},
            "runs": {"377": {"n_frames": 11, "fps": 29.97}},
            "caption": "made-up test data",
            "label": "made-up test data",
        },
    }  # as tools/build_ib_page.py writes it


def run(tmp_path, report, dem, actions):
    out = tmp_path / f"page{len(list(tmp_path.glob('page*')))}"
    index = B.build_page([report], out)
    BD.finish(out, dem)
    (tmp_path / "p.js").write_text(page_js(index))
    (tmp_path / "stub2.js").write_text(STUB2)
    (tmp_path / "spec.json").write_text(json.dumps({"actions": actions}))
    o = subprocess.run(
        ["node", str(tmp_path / "stub2.js"), str(tmp_path / "p.js"), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert o.returncode == 0, o.stderr
    return json.loads(o.stdout)


def rows_of(text):
    return list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))


EXPORT = [{"hash": "#results"}, {"button": "Export"}, {"button": "Download"}]


@needs_node
def test_only_physics_viewers_open_export_and_download_their_physics_results(
    tmp_path, page_report, blocks
):
    res = run(tmp_path, page_report, demo(blocks, ["gmr:pd", "gmr:yahmp"]), EXPORT)
    s = [x["rootText"] for x in res["snaps"]]
    assert (
        "Physics results (simulator runs)" in s[0]
        and "Joint effort" in s[0]
        and "not available: the simulation declares effort_receipts: none" in s[0]
    )
    assert (
        "What to include" in s[1]
        and "Physics results (CSV)" in s[1]
        and "Needs a kinematic viewer" in s[1]
    )  # the export panel opens
    assert res["downloads"] == [
        "interactionbench_handshake_377_physics_results.csv"
    ]  # no kinematic summary for physics viewers
    text = res["blobs"][-1]
    head = [ln for ln in text.splitlines() if ln.startswith("#")]
    assert head == [
        "# Viewer 1: source=InterHuman; type=handshake; clip=377; "
        "method=gmr; mode=pd; policy=none; run_id=r1; retargeter=gmr; "
        "controller=pd; execution_status=completed",
        "# Viewer 2: source=InterHuman; type=handshake; clip=377; "
        "method=gmr; mode=yahmp; policy=none; run_id=r2; retargeter=gmr; "
        "controller=yahmp; execution_status=completed",
    ]
    rows = rows_of(text)
    assert {r["run_id"] for r in rows} == {"r1", "r2"} and {r["controller"] for r in rows} == {
        "pd",
        "yahmp",
    }
    first = {(r["controller"], r["metric"]): r for r in rows}
    assert (
        first[("pd", "First fall (either robot)")]["value"] == "0.1"
        and first[("yahmp", "First fall (either robot)")]["value"] == ""
    )
    assert first[("pd", "Ticks with robot-robot contact")]["value"] == "1"
    assert first[("pd", "Joint effort clamped share, robot 1")]["value"] == "1"
    eff = first[("yahmp", "Peak measured joint effort, robot 1")]
    assert eff["value"] == "" and eff["note"].startswith(
        "not available: the simulation declares effort_receipts: none"
    )  # never 0
    assert "AFTER A FALL" in first[("pd", "Hand gap, window mean, physics output")]["note"]
    assert not any(
        r["metric"].startswith(("Average workspace", "Robot overlap")) for r in rows
    )  # no kinematic metric in it


@needs_node
def test_a_mixed_export_keeps_kinematic_and_physics_numbers_in_separate_files(
    tmp_path, page_report, blocks
):
    res = run(tmp_path, page_report, demo(blocks, ["gmr:kinematic", "gmr:pd"]), EXPORT)
    assert res["downloads"] == ["interactionbench_handshake_377_export.zip"]
    z = zipfile.ZipFile(io.BytesIO(bytes(int(b) for b in res["blobs"][-1].split(","))))
    assert z.namelist() == [
        "interactionbench_handshake_377_metrics_summary.csv",
        "interactionbench_handshake_377_physics_results.csv",
    ]
    summary, physics = (z.read(n).decode() for n in z.namelist())
    assert [ln for ln in summary.splitlines() if ln.startswith("#")] == [
        "# Viewer 1: source=InterHuman; type=handshake; clip=377; "
        "method=gmr; mode=kinematic; policy=none"
    ]
    assert "Viewer 2" not in summary  # the physics viewer gets no kinematic column
    assert [ln for ln in physics.splitlines() if ln.startswith("#")][0].startswith(
        "# Viewer 2: "
    ) and "Viewer 1" not in physics
    assert {r["viewer"] for r in rows_of(physics)} == {"Viewer 2"}


@needs_node
def test_a_physics_viewer_can_be_left_out_of_the_export(tmp_path, page_report, blocks):
    acts = [
        {"hash": "#results"},
        {"button": "Export"},
        {"change": "Viewer 2", "target": {"checked": False}},
        {"button": "Download"},
    ]
    res = run(tmp_path, page_report, demo(blocks, ["gmr:pd", "gmr:yahmp"]), acts)
    rows = rows_of(res["blobs"][-1])
    assert res["downloads"] == ["interactionbench_handshake_377_physics_results.csv"] and {
        r["controller"] for r in rows
    } == {"pd"}


@needs_node
def test_each_physics_card_and_results_column_names_its_own_runs_human_source(
    tmp_path, page_report, blocks
):
    """A manifest that mixes sources (tools/build_ib_page.human_provenance): each run's own label,
    never the page-wide one in its place."""
    named, stand = (
        "human: SMPL-X import by smplx_blender_addon 1.2 (as named in its import receipt)",
        "human: stand-in SMPL-X extraction (python smplx, not the Blender add-on), provisional",
    )
    dem = demo(blocks, ["gmr:pd", "omni:yahmp"])
    dem["choices"]["377"]["omni"] = {"kinematic": None, "pd": None, "yahmp": None}
    dem["physics"]["377"]["omni"] = blocks
    dem["viewer3d"]["replays"]["377"]["omni"] = {
        m: f"377_omni_{m}" for m in ("kinematic", "pd", "yahmp")
    }
    dem["viewer3d"].update(
        label="human: sources differ between runs (see each viewer)",
        caption="human: sources differ between runs (see each viewer)",
        human={"377": {"gmr": named, "omni": stand}},
    )
    snaps = run(tmp_path, page_report, dem, [{"hash": "#viewer"}, {"hash": "#results"}])["snaps"]
    viewer, results = snaps[-2]["rootText"], snaps[-1]["rootText"]
    assert (
        viewer.count(named) >= 1 and viewer.count(stand) >= 1
    )  # the GMR card and the OmniRetarget card
    assert (
        "Human motion" in results
        and named in results
        and stand in results
        and "sources differ between runs" in results
    )


@needs_node
def test_the_viewer_tab_cards_show_unavailable_effort_and_counted_contacts(
    tmp_path, page_report, blocks
):
    s = run(tmp_path, page_report, demo(blocks, ["gmr:pd", "gmr:yahmp"]), [{"hash": "#viewer"}])[
        "snaps"
    ][-1]["rootText"]
    assert (
        "Joint effort: not available: the simulation declares effort_receipts: none" in s
    )  # the YAHMP card: never 0
    assert (
        "Joint effort: clamped share 1 / 0" in s
        and "Robot-robot contact: 1 ticks (1 contact rows" in s
    )  # the PD card
    assert (
        "Run r1 · completed" in s
        and "Run r2 · completed" in s
        and "NaN" not in s
        and not re.search(r"(·|:) undefined|undefined (·|/)", s)
    )  # no JS leak
