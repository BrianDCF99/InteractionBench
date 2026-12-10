"""InteractionBench adapter (kinematic part). All data is made up and tiny; nothing here is motion
data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_adapters import CFG, MINI_XML, N_DOF

from evalkit.adapters import fk
from evalkit.adapters.common import AdapterError
from evalkit.adapters.ib import (
    SMPL22,
    convert_reference,
    model_bundle_sha256,
    read_receipt,
    read_reference,
    report_lines,
    sha256_file,
)
from evalkit.cli import main
from evalkit.io import load_npz

T, STEP_NS = 21, 16_683_350  # 59.94 Hz
NQ = 7 + N_DOF


def make_qpos(t, shift):
    q = np.zeros((t, NQ))
    q[:, 2] = 0.9
    q[:, 0] = shift + 0.01 * np.arange(t)
    q[:, 3] = 1.0
    q[:, 7] = 0.1 * np.sin(np.arange(t))  # left hip pitch moves
    return q


def bundle(model_xml):
    """The model bundle digest computed here from its definition (not with the code under test):
    sha256 of the canonical JSON
    {"entrypoint": name, "files": {posix path relative to the model folder: sha256 of the file}}."""
    root = Path(model_xml).parent
    files = {
        q.relative_to(root).as_posix(): hashlib.sha256(q.read_bytes()).hexdigest()
        for q in sorted(root.rglob("*"))
        if q.is_file()
    }
    return hashlib.sha256(
        json.dumps(
            {"entrypoint": Path(model_xml).name, "files": files},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_fixture(
    tmp_path,
    *,
    stand_in=True,
    times=None,
    joints=SMPL22,
    actors=("person1", "person2"),
    provenance=None,
    xml=MINI_XML,
):
    """A reference, its model folder (model/g1.xml plus a made-up mesh asset) and its import, with
    the identities InteractionBench records:
    each actor's model_sha256 and the provenance targets = the model bundle digest;
    provenance.source.sha256 = the joint-motion.json hash;
    the receipt lists that hash among its outputs; provenance.source.import records the receipt's
    hash."""
    d = tmp_path / "run"
    imp = d / "import"
    imp.mkdir(parents=True)
    (d / "model" / "assets").mkdir(parents=True)
    (d / "model" / "g1.xml").write_text(xml)
    (d / "model" / "assets" / "made_up_mesh.stl").write_bytes(b"not a real mesh")
    times = list(range(0, T * STEP_NS, STEP_NS)) if times is None else times
    jm = {
        "schema": "interactionbench.joint-motion.v1",
        "times_ns": list(range(0, T * STEP_NS, STEP_NS)),
        "actors": {
            a: {
                "joints": list(joints),
                "positions": (
                    np.arange(T)[:, None, None] * 0.001 + i + np.zeros((T, 22, 3))
                ).tolist(),
                "rotations_wxyz": [],
            }
            for i, a in enumerate(actors)
        },
    }
    (imp / "joint-motion.json").write_text(json.dumps(jm))
    addon = (
        {"name": "STAND-IN: python smplx 0.1.28 (not the Blender add-on)"}
        if stand_in
        else {"name": "smplx_blender_addon"}
    )
    (imp / "import-receipt.json").write_text(
        json.dumps(
            {
                "schema": "interactionbench.motion-import.v1",
                "status": "complete",
                "addon": addon,
                "blender": {"version": "5.2"},
                "source": {"name": "x.pkl"},
                "outputs": {"joint-motion.json": {"sha256": sha(imp / "joint-motion.json")}},
            }
        )
    )
    b = bundle(d / "model" / "g1.xml")
    prov = {
        "retargeter": {
            "identity": {
                "name": "gmr",
                "distribution": {"name": "interactionbench-gmr", "version": "0.3.0"},
            }
        },
        "source": {
            "path": "source/joint-motion.json",
            "sha256": sha(imp / "joint-motion.json"),
            "import": {
                "receipt": "import-receipt.json",
                "receipt_sha256": sha(imp / "import-receipt.json"),
                "status": "matched",
            },
        },
        "targets": {a: b for a in actors},
    }
    ref = {
        "schema": "interactionbench.reference.v1",
        "times_ns": times,
        "actors": {
            a: {"model_sha256": b, "qpos": make_qpos(len(times), i).tolist(), "qvel": []}
            for i, a in enumerate(actors)
        },
        "provenance": prov if provenance is None else provenance(prov),
    }
    (d / "reference.json").write_text(json.dumps(ref))
    return d


MODEL = Path("model") / "g1.xml"  # the model inside a fixture folder: d / MODEL


def resync(d):
    """After a test edited a fixture file on purpose: record the edited files' identities again
    (receipt outputs, the reference's source,
    receipt and model digests), so the inputs are consistent and a LATER check is the one
    exercised."""
    imp = d / "import"
    rc = json.loads((imp / "import-receipt.json").read_text())
    rc["outputs"]["joint-motion.json"]["sha256"] = sha(imp / "joint-motion.json")
    (imp / "import-receipt.json").write_text(json.dumps(rc))
    ref = json.loads((d / "reference.json").read_text())
    b = bundle(d / MODEL)
    ref["provenance"]["source"]["sha256"] = sha(imp / "joint-motion.json")
    ref["provenance"]["source"]["import"]["receipt_sha256"] = sha(imp / "import-receipt.json")
    ref["provenance"]["targets"] = {a: b for a in ref["actors"]}
    for a in ref["actors"]:
        ref["actors"][a]["model_sha256"] = b
    (d / "reference.json").write_text(json.dumps(ref))


def test_read_reference_checks(tmp_path):
    d = write_fixture(tmp_path)
    ref = read_reference(d / "reference.json")
    assert sorted(ref["actors"]) == ["person1", "person2"] and ref["actors"]["person1"].shape == (
        T,
        NQ,
    )
    bad = json.loads((d / "reference.json").read_text())
    bad["schema"] = "other"
    (d / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(AdapterError, match="schema"):
        read_reference(d / "bad.json")
    one = json.loads((d / "reference.json").read_text())
    del one["actors"]["person2"]
    (d / "one.json").write_text(json.dumps(one))
    with pytest.raises(AdapterError, match="two actors"):
        read_reference(d / "one.json")
    nan = json.loads((d / "reference.json").read_text())
    nan["actors"]["person1"]["qpos"][3][4] = float("nan")
    (d / "nan.json").write_text(json.dumps(nan))
    with pytest.raises(AdapterError, match="finite"):
        read_reference(d / "nan.json")


def test_convert_stride_frames_and_fk(tmp_path):
    d = write_fixture(tmp_path)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    assert (
        clip.n_frames == 11
        and clip.fps == pytest.approx(29.97)
        and clip.source == "reference"
        and not clip.root_pinned
    )
    assert clip.pos_h1.shape == (11, 22, 3) and clip.pos_r1.shape[0] == 11
    q = make_qpos(T, 0)[::2]  # robot frame i is native frame 2i
    np.testing.assert_allclose(clip.qpos_r1, q)
    np.testing.assert_allclose(clip.pos_r1[:, clip.link_names.index("pelvis")], q[:, :3])
    assert clip.pos_h1[3, 0, 0] == pytest.approx(
        0.001 * 6
    )  # human frame i = native frame 2i too (same times_ns)
    assert clip.sole_z_r1.shape == (11, 2)


def test_provenance_records_hashes_actor_map_and_stand_in(tmp_path):
    d = write_fixture(tmp_path)
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    p = json.loads(clip.provenance)
    assert p["reference"]["sha256"] == sha256_file(d / "reference.json") and p["model"][
        "sha256"
    ] == sha256_file(d / MODEL)  # the XML file alone
    assert (
        p["model"]["bundle_sha256"] == bundle(d / MODEL) != p["model"]["sha256"]
        and p["model"]["bundle_files"] == 2
    )  # the model's identity: XML + asset
    assert (
        p["lineage"]["status"] == "verified"
        and p["lineage"]["receipt_recorded_by_reference"] is True
    )
    assert p["import"]["joint_motion_sha256"] == sha256_file(d / "import" / "joint-motion.json")
    assert p["import"]["receipt_sha256"] == sha256_file(d / "import" / "import-receipt.json")
    assert p["smplx_stand_in"] is True and p["actor_map"] == {
        "robot1": "person1",
        "robot2": "person2",
        "human1": "person1",
        "human2": "person2",
    }
    assert (
        p["resample"].startswith("stride 2")
        and p["floor_snap"] == "none"
        and p["smoothing"] == "none"
    )
    text = "\n".join(report_lines(clip))
    assert (
        "INTERACTIONBENCH RUN 999/ib_gmr" in text
        and "STAND-IN" in text
        and p["reference"]["sha256"][:16] in text
    )


def test_blender_import_is_not_flagged_as_stand_in(tmp_path):
    d = write_fixture(tmp_path, stand_in=False)
    assert read_receipt(d / "import")["stand_in"] is False
    clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    assert "STAND-IN" not in "\n".join(report_lines(clip))


def test_stand_in_module_is_not_hidden_by_a_display_name():
    from evalkit.adapters.ib import human_import

    human = human_import(
        {"addon": {"name": "SMPL-X extraction", "module": "STAND-IN: python smplx"}}
    )
    assert human["stand_in"] is True and "provisional" in human["label"]


def test_human_import_is_what_the_receipt_records_stand_in_named_or_unknown(tmp_path):
    from evalkit.adapters.ib import human_import

    s = human_import({"addon": {"name": "STAND-IN: python smplx 0.1.28 (not the Blender add-on)"}})
    assert (
        s["kind"] == "stand_in"
        and s["stand_in"] is True
        and "stand-in" in s["label"]
        and "provisional" in s["label"]
    )
    assert (
        human_import(
            {"addon": {"module": "x"}, "blender": {"note": "Stand-In for the Blender step"}}
        )["stand_in"]
        is True
    )
    # the shape `interactionbench import-motion` writes: addon.module and a version list; the name
    # is shown as recorded, never called final
    r = human_import(
        {
            "addon": {
                "module": "bl_ext.user_default.smplx_blender_addon",
                "version": [2024, 1, 0],
                "files_sha256": {},
            },
            "blender": {"version_output": "Blender 4.2.0"},
        }
    )
    assert (
        r["kind"] == "recorded"
        and r["stand_in"] is False
        and r["tool"] == "bl_ext.user_default.smplx_blender_addon 2024.1.0"
    )
    assert "bl_ext.user_default.smplx_blender_addon 2024.1.0" in r["label"] and not any(
        w in r["label"].lower() for w in ("stand-in", "provisional", "final")
    )
    for receipt in (
        {},
        {"addon": {}},
        {"addon": {"name": "  "}},
        {"addon": "smplx"},
        {"addon": None, "blender": {"version": "5.2"}},
    ):
        u = human_import(receipt)
        assert (
            u["kind"] == "unknown"
            and u["stand_in"] is None
            and "unknown" in u["label"]
            and "stand-in" not in u["label"]
        ), receipt
    # through the conversion: a receipt that names no add-on gives null (not False) and no stand-in
    # warning
    d = write_fixture(tmp_path)
    rc = json.loads((d / "import" / "import-receipt.json").read_text())
    del rc["addon"]
    (d / "import" / "import-receipt.json").write_text(json.dumps(rc))
    resync(d)
    p = json.loads(
        convert_reference(
            d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
        ).provenance
    )
    assert (
        p["smplx_stand_in"] is None
        and p["smplx_stand_in_note"] is None
        and p["human_import"]["kind"] == "unknown"
    )


def test_refuses_mismatched_inputs(tmp_path):
    d = write_fixture(
        tmp_path, times=list(range(0, (T + 1) * STEP_NS, STEP_NS))
    )  # reference has one more sample than the human
    with pytest.raises(AdapterError, match="times_ns"):
        convert_reference(
            d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="m"
        )
    d2 = write_fixture(tmp_path / "b", joints=tuple(reversed(SMPL22)))
    with pytest.raises(AdapterError, match="SMPL order"):
        convert_reference(
            d2 / "reference.json", d2 / MODEL, d2 / "import", CFG, clip_id="999", method="m"
        )
    d3 = write_fixture(tmp_path / "c", actors=("a", "b"))
    jm = json.loads((d3 / "import" / "joint-motion.json").read_text())
    jm["actors"] = {"x": jm["actors"]["a"], "y": jm["actors"]["b"]}
    (d3 / "import" / "joint-motion.json").write_text(json.dumps(jm))
    resync(d3)
    with pytest.raises(AdapterError, match="actors"):
        convert_reference(
            d3 / "reference.json", d3 / MODEL, d3 / "import", CFG, clip_id="999", method="m"
        )
    d4 = write_fixture(tmp_path / "d")
    (d4 / MODEL).write_text(
        MINI_XML.replace('<joint name="waist_yaw_joint" axis="0 0 1" range="-2.6 2.6"/>', "")
    )  # one joint fewer: nq differs
    with pytest.raises(
        AdapterError, match="targets model bundle"
    ):  # first: not the model the reference targets
        convert_reference(
            d4 / "reference.json", d4 / MODEL, d4 / "import", CFG, clip_id="999", method="m"
        )
    resync(d4)  # recorded as its target: the qpos width is checked
    with pytest.raises(AdapterError, match="qpos"):
        convert_reference(
            d4 / "reference.json", d4 / MODEL, d4 / "import", CFG, clip_id="999", method="m"
        )


def test_uneven_time_steps_are_refused(tmp_path):
    times = list(range(0, T * STEP_NS, STEP_NS))
    times[10] += 5_000_000
    d = write_fixture(tmp_path, times=times)
    jm = json.loads((d / "import" / "joint-motion.json").read_text())
    jm["times_ns"] = times
    (d / "import" / "joint-motion.json").write_text(json.dumps(jm))
    resync(d)
    with pytest.raises(AdapterError, match="evenly spaced"):
        convert_reference(
            d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="m"
        )


CAPSULES = """<mujoco><worldbody><body name="foot" pos="0 0 1"><freejoint/>
  <geom type="capsule" size="0.01 0.05" pos="0 0 0"/>
  <geom type="capsule" size="0.02 0.04" pos="0 0 -0.2" euler="0 90 0"/></body></worldbody></mujoco>"""  # noqa: E501 (embedded fixture source kept verbatim)


def test_sole_z_counts_capsules_with_their_axis(tmp_path):
    p = tmp_path / "c.xml"
    p.write_text(CAPSULES)
    m = fk.load_model(p)
    q = np.zeros((2, m.nq))
    q[:, 2] = 1.0
    q[:, 3] = 1.0
    z = fk.foot_sole_z(m, q, ["foot"])
    assert (
        z[0, 0] == pytest.approx(0.8 - 0.02)
        # the horizontal capsule at z 0.8 reaches 0.78 (radius only); the vertical one at z 1
        # reaches
        # 0.94
    )
    q[1, 3:7] = [
        np.cos(np.pi / 4),
        0,
        np.sin(np.pi / 4),
        0,
    ]  # body turned 90 deg about y: the vertical capsule is now horizontal
    z = fk.foot_sole_z(m, q, ["foot"])
    assert (
        z[1, 0] == pytest.approx(1.0 - 0.04 - 0.02)
        # the second capsule's axis is now vertical (centre z 1): 0.94; the first is horizontal
        # (0.99)
    )


def test_cli_convert_ib_writes_a_loadable_npz(tmp_path, capsys):
    d = write_fixture(tmp_path)
    cfg_path = tmp_path / "robot.yaml"
    cfg_path.write_text("robot: mini\nfoot_links: [left_ankle_roll_link, right_ankle_roll_link]\n")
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
                str(tmp_path / "out"),
                "--robot-config",
                str(cfg_path),
            ]
        )
        == 0
    )
    clip = load_npz(tmp_path / "out" / "999_ib_gmr.npz")
    assert (
        clip.n_frames == 11
        and clip.method == "ib_gmr"
        and json.loads(clip.provenance)["smplx_stand_in"] is True
    )
    assert "python smplx package" in capsys.readouterr().out


# ---------------- lineage: the reference, the model and the human import must be the ones recorded
# together ----------------
def _convert(d):
    return convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )


def test_bundle_digest_is_interactionbenchs_definition_and_covers_the_assets(tmp_path):
    d = write_fixture(tmp_path)
    got, n = model_bundle_sha256(d / MODEL)
    assert got == bundle(d / MODEL) and n == 2 and got != sha(d / MODEL)
    (d / "model" / "assets" / "made_up_mesh.stl").write_bytes(
        b"another mesh"
    )  # same XML, changed asset: another bundle
    assert model_bundle_sha256(d / MODEL)[0] != got
    with pytest.raises(AdapterError, match="targets model bundle"):
        _convert(d)


def test_a_moved_body_in_the_model_is_refused(tmp_path):
    d = write_fixture(tmp_path)
    (d / MODEL).write_text(
        MINI_XML.replace('<body name="pelvis" pos="0 0 0.9">', '<body name="pelvis" pos="0 0 1.3">')
    )  # 0.4 m higher: link positions move
    with pytest.raises(AdapterError, match="targets model bundle"):
        _convert(d)


def test_a_shifted_human_with_the_same_times_is_refused(tmp_path):
    d = write_fixture(tmp_path)
    jm = json.loads((d / "import" / "joint-motion.json").read_text())
    for a in jm["actors"].values():
        a["positions"] = (
            np.asarray(a["positions"]) + 100.0
        ).tolist()  # 100 m away, same timestamps and actor names
    (d / "import" / "joint-motion.json").write_text(json.dumps(jm))
    with pytest.raises(AdapterError, match="not the one this reference came from"):
        _convert(d)


def test_unverified_lineage_is_refused(tmp_path):
    def no_source(prov):
        prov = dict(prov)
        del prov["source"]
        return prov

    d = write_fixture(tmp_path, provenance=no_source)
    with pytest.raises(AdapterError, match="records no source sha256"):
        _convert(d)
    d2 = write_fixture(tmp_path / "b")
    ref = json.loads((d2 / "reference.json").read_text())
    del ref["actors"]["person1"]["model_sha256"]
    (d2 / "reference.json").write_text(json.dumps(ref))
    with pytest.raises(AdapterError, match="records no model bundle digest"):
        _convert(d2)
    d3 = write_fixture(tmp_path / "c")
    rc = json.loads((d3 / "import" / "import-receipt.json").read_text())
    del rc["outputs"]
    (d3 / "import" / "import-receipt.json").write_text(json.dumps(rc))
    with pytest.raises(AdapterError, match="lists no sha256"):
        _convert(d3)


def test_a_receipt_of_another_import_is_refused(tmp_path):
    d = write_fixture(tmp_path)
    rc = json.loads((d / "import" / "import-receipt.json").read_text())
    rc["blender"] = {"version": "5.3"}  # same outputs, another receipt
    (d / "import" / "import-receipt.json").write_text(json.dumps(rc))
    with pytest.raises(AdapterError, match="records import receipt"):
        _convert(d)
    d2 = write_fixture(tmp_path / "b")
    ref = json.loads((d2 / "reference.json").read_text())
    ref["provenance"]["source"]["import"]["status"] = "source_differs_from_receipt"
    (d2 / "reference.json").write_text(json.dumps(ref))
    with pytest.raises(AdapterError, match="not 'matched'"):
        _convert(d2)


def test_a_symlink_in_the_model_bundle_is_refused(tmp_path):
    d = write_fixture(tmp_path)
    (d / "model" / "link.stl").symlink_to(d / "model" / "assets" / "made_up_mesh.stl")
    with pytest.raises(AdapterError, match="symlink"):
        model_bundle_sha256(d / MODEL)
