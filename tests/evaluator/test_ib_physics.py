"""Physics section from an InteractionBench outcome. All data is made up and tiny; nothing here is
motion data."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from test_adapters import CFG, N_DOF
from test_ib_adapter import MODEL, STEP_NS, bundle, sha, write_fixture

from evalkit import ib_physics as IP
from evalkit.adapters.common import AdapterError
from evalkit.adapters.ib import convert_reference
from evalkit.adapters.ib_outcome import OUTCOME_SCHEMA, read_outcome
from evalkit.scenarios.scenario import load_scenario

DT_NS = 5_000_000
N_TICKS = 400  # 2 s at 200 Hz; the reference covers the first 0.33 s
FALL_S = 0.1  # robot 1's pelvis drops at this time and stays down
CAPS = {
    "contact_observation": "solver_step",
    "effort_receipts": "per_tick",
    "external_effects": "none",
}


def identities(d):
    """What InteractionBench records in an outcome manifest about its inputs, for the fixture
    folder d (test_ib_adapter.write_fixture)."""
    b = bundle(d / MODEL)
    return {
        "reference_sha256": sha(d / "reference.json"),
        "source_sha256": sha(d / "import" / "joint-motion.json"),
        "models": {a: {"sha256": b} for a in ("person1", "person2")},
    }


def write_outcome(
    run_dir,
    d=None,
    *,
    status="completed",
    fall_s=FALL_S,
    dip_only=None,
    rr_contact=True,
    schema=OUTCOME_SCHEMA,
    n_ticks=N_TICKS,
    state_every=1,
    no_state=None,
    caps=CAPS,
    efforts=None,
    extra_contacts=None,
    edit=None,
):
    """run.sqlite3 with two actors: person1 falls at fall_s (pelvis 0.9 -> 0.1 m), person2 stays
    up. With d (a fixture folder) the outcome is that
    reference's run: a copy of its reference.json beside the database and the identities in the
    manifest. Tick 0 is the reset row (no efforts).
    state_every / no_state=(t0, t1): which ticks carry a sampled state; efforts(tick, actor) ->
    receipts or None; extra_contacts(tick) -> rows; edit(manifest)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(run_dir / "run.sqlite3")
    con.executescript(
        "create table run (id integer primary key, manifest text not "
        "null, result text, timing text);"
        "create table step (tick integer primary key, state text, "
        "contacts text not null, effects text not null, commands text "
        "not null, efforts text not null);"
    )
    man = {
        "schema": schema,
        "run_id": "r1",
        "timestep_ns": DT_NS,
        "models": {"person1": {}, "person2": {}},
        "setup_sha256": "ab" * 32,
        "reference_sha256": None,
        "source_sha256": None,
        "setup": {"controller": {"name": "pd", "settings": {"kp": 30.0, "kd": 2.0}}},
        "simulation": {"capabilities": dict(caps)},
        "interactionbench_version": "0.3.0",
    }
    if d is not None:
        man.update(identities(d))
        (run_dir / "reference.json").write_bytes(
            (d / "reference.json").read_bytes()
        )  # the outcome keeps a copy of its reference
    if edit:
        edit(man)
    con.execute(
        "insert into run values (1, ?, ?, '{}')", (json.dumps(man), json.dumps({"status": status}))
    )
    for tick in range(n_ticks):
        t = tick * DT_NS / 1e9
        z1 = 0.9 if t < fall_s - 1e-9 else 0.1
        if (
            dip_only is not None
        ):  # a short dip of dip_only seconds starting at fall_s, then up again
            z1 = 0.1 if fall_s - 1e-9 <= t < fall_s + dip_only - 1e-9 else 0.9
        n = (
            t / (STEP_NS / 1e9)
            # reference sample number at this time: the reference moves in x and in the left hip
            # pitch
        )

        def conf(z, shift, n=n):
            return [shift + 0.01 * n, 0.0, z, 1.0, 0.0, 0.0, 0.0, 0.1 * np.sin(n)] + [0.0] * (
                N_DOF - 1
            )

        state = {
            "tick": tick,
            "time_s": t,
            "actors": {
                "person1": {
                    "configuration": conf(z1, 0.0),
                    "velocity": [],
                    "body_poses": {"pelvis": [0, 0, z1, 1, 0, 0, 0]},
                },
                "person2": {
                    "configuration": conf(0.9, 1.0),
                    "velocity": [],
                    "body_poses": {"pelvis": [0, 0, 0.9, 1, 0, 0, 0]},
                },
            },
        }
        sampled = tick % state_every == 0 and not (
            no_state and no_state[0] - 1e-9 <= t < no_state[1] - 1e-9
        )
        contacts = []
        if z1 < 0.5:  # person1's pelvis lies on the floor: 10 N up on it
            contacts.append(
                {
                    "body_a": "world",
                    "body_b": "person1/pelvis",
                    "force_on_b": [0, 0, 10.0],
                    "normal": [0, 0, 1],
                    "point": [0, 0, 0],
                }
            )
        contacts.append(
            {
                "body_a": "person2/left_ankle_roll_link",
                "body_b": "world",
                "force_on_b": [0, 0, -50.0],
                "normal": [0, 0, 1],
                "point": [0, 0, 0],
            }
        )  # 50 N up on person2 (A)
        if rr_contact and tick == 300:
            contacts.append(
                {
                    "body_a": "person1/left_wrist_yaw_link",
                    "body_b": "person2/right_wrist_yaw_link",
                    "force_on_b": [3.0, 0, 0],
                    "normal": [1, 0, 0],
                    "point": [0, 0, 0],
                }
            )
        contacts += extra_contacts(tick) if extra_contacts else []
        eff = {}
        if tick > 0:
            for a in ("person1", "person2"):
                e = (
                    efforts(tick, a)
                    if efforts
                    else {
                        "hip": {
                            "requested": 5.0,
                            "accepted": 4.0 if a == "person1" else 5.0,
                            "measured": 4.0,
                        }
                    }
                )
                if e is not None:
                    eff[a] = e
        con.execute(
            "insert into step values (?,?,?,?,?,?)",
            (
                tick,
                json.dumps(state) if sampled else None,
                json.dumps(contacts),
                "[]",
                "{}",
                json.dumps(eff),
            ),
        )
    con.commit()
    con.close()
    return run_dir


@pytest.fixture
def setup(tmp_path):
    d = write_fixture(tmp_path)
    ref_clip = convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )
    out_dir = write_outcome(tmp_path / "outcome", d)
    return SimpleNamespace(d=d, ref=ref_clip, out=out_dir, tmp=tmp_path, xml=d / MODEL)


def test_read_outcome_force_bookkeeping(setup):
    o = read_outcome(setup.out, ["person1", "person2"])
    assert (
        o["run_id"] == "r1"
        and o["n_ticks"] == N_TICKS
        and o["status"] == "completed"
        and o["controller"]["name"] == "pd"
    )
    k = int(FALL_S / (DT_NS / 1e9))
    np.testing.assert_allclose(
        o["floor_net_force"][k + 1, 0], [0, 0, 10.0]
    )  # force_on_b acts on person1's pelvis (B)
    np.testing.assert_allclose(
        o["floor_net_force"][k + 1, 1], [0, 0, 50.0]
    )  # person2 is body A: the opposite of force_on_b acts on it
    assert o["floor_net_force"][0, 0].tolist() == [0, 0, 0]
    np.testing.assert_allclose(
        o["robot_robot_net_force"][300, 0], [-3.0, 0, 0]
    ) and np.testing.assert_allclose(o["robot_robot_net_force"][300, 1], [3.0, 0, 0])
    assert (
        o["torso_floor_force"][k + 1, 0] == pytest.approx(10.0)
        and o["torso_floor_force"][:, 1].max() == 0.0
    )  # a foot is not a torso
    assert o["effort"]["status"] == "available" and o["effort"]["clamped_fraction"] == [
        pytest.approx(1.0),
        0.0,
    ]  # person1's effort is always clamped, person2's never
    assert (
        o["effort"]["ticks_with_receipts"] == [N_TICKS - 1] * 2
    )  # every transition tick; the reset row (tick 0) has none
    assert (
        o["robot_robot_contact_count"][300] == 1
        and o["robot_robot_contact_count"].sum() == 1
        and o["floor_contact_count"][0].tolist() == [0, 1]
    )


def test_read_outcome_refusals(setup):
    bad = write_outcome(setup.tmp / "unfin", status="failed")
    with pytest.raises(AdapterError, match="not finalized"):
        read_outcome(bad, ["person1", "person2"])
    with pytest.raises(AdapterError, match="schema"):
        read_outcome(
            write_outcome(setup.tmp / "old", schema="interactionbench.run.sqlite.v1"),
            ["person1", "person2"],
        )
    with pytest.raises(AdapterError, match="actors"):
        read_outcome(setup.out, ["a", "b"])


def test_fall_rule_a_needs_the_stretch_to_last():
    t = np.arange(0, 1, 0.005)
    z = np.full(len(t), 0.9)
    z[(t >= 0.3) & (t < 0.45)] = 0.1  # 0.15 s low: not a fall
    assert IP.fall_rule_a(t, z, 0.005) is None
    z[(t >= 0.6) & (t < 0.85)] = 0.1  # 0.25 s low: a fall, at the start of the stretch
    assert IP.fall_rule_a(t, z, 0.005) == pytest.approx(0.6)


def test_physics_clip_and_checks(setup):
    sim, out, info = IP.physics_clip(setup.ref, setup.out, setup.xml, CFG)
    assert (
        sim.source == "physics_output"
        and not sim.root_pinned
        and sim.n_frames == setup.ref.n_frames == 11
    )
    assert info["max_sample_time_error_ms"] <= 2.5 + 1e-6
    assert sim.pos_r1[0, sim.link_names.index("pelvis"), 2] == pytest.approx(0.9) and sim.pos_r1[
        5, sim.link_names.index("pelvis"), 2
    ] == pytest.approx(0.1)
    assert sim.contact_forces.shape == (11, 2, 3)
    other = write_outcome(setup.tmp / "other", setup.d)
    (other / "reference.json").write_text(
        (setup.d / "reference.json").read_text().replace("0.9", "0.8")
    )  # a different reference
    with pytest.raises(AdapterError, match="not the reference"):
        IP.physics_clip(setup.ref, other, setup.xml, CFG)
    with pytest.raises(AdapterError, match="no reference.json"):
        IP.physics_clip(setup.ref, write_outcome(setup.tmp / "bare"), setup.xml, CFG)
    with pytest.raises(
        AdapterError, match=r"database schema is 'interactionbench.outcome.sqlite.v2'"
    ):  # refused at the identity check
        IP.check_lineage(
            setup.ref,
            write_outcome(setup.tmp / "v2", setup.d, schema="interactionbench.outcome.sqlite.v2"),
            setup.xml,
        )


def kin_result():
    return {
        "meta": {"height_ratio_robot_over_human": 0.9},
        "scenario": {"windows": [[2, 11]]},
        "in_window": {"success": {"distance_std": {"success": True}}},
    }


def test_block_fall_time_marks_and_values(setup):
    scn = load_scenario("handshake")
    b = IP.physics_block(setup.ref, setup.out, setup.xml, CFG, scn, kin_result())
    assert list(b)[:2] == ["schema", "schema_version"]  # the block's own version, first
    assert (b["schema"], b["schema_version"]) == ("interaction-eval.physics-ib.v1", 1)
    f = b["fall"]
    assert (
        f["robot1"]["fell"]
        and f["robot1"]["time_s"] == pytest.approx(FALL_S)
        and not f["robot2"]["fell"]
        and f["robot2"]["time_s"] is None
    )
    assert (
        f["first_fall_time_s"] == pytest.approx(FALL_S) and f["first_fall_frame"] == 3
    )  # ceil(0.1 s * 29.97 fps)
    assert (
        f["robot1"]["torso_floor_contact_time_s"] == pytest.approx(FALL_S)
        and f["robot1"]["pdf_rule_first_frame"] is not None
    )
    it = b["interaction"]
    assert (
        it["window_frames"] == 9
        and it["window_frames_before_first_fall"] == 1
        and it["window_frames_after_first_fall"] == 8
    )  # window starts at frame 2, fall at frame 3
    assert (
        it["hand_gap_cm"]["measured_after_a_fall"]
        and "AFTER A FALL: 8 of 9" in it["hand_gap_cm"]["mark"]
    )
    assert it["success"]["physics"]["status"] == "available" and it["success"][
        "kinematic_reference"
    ] == {"distance_std": True}
    assert it["success"]["physics"]["results"]["distance_std"]["success"] is False
    assert it["success"]["physics"]["results"]["distance_std"]["n_window_frames"] == 9
    tr = b["tracking"]
    assert (
        tr["frames_before_first_fall"] == 3
        and "AFTER A FALL for frames 3..10" in tr["all_frames_after_a_fall"]
    )
    assert (
        tr["all_frames"]["robot2"]["mpjpe_m"] < 0.01
    )  # robot 2 follows its reference (up to the 2.5 ms sampling)
    assert (
        tr["all_frames"]["robot1"]["mpjpe_m"] > 0.1
        and tr["before_first_fall"]["robot1"]["mpjpe_m"] < 0.01
    )
    cf = b["contact_force"]
    assert (
        cf["robot_robot"]["ticks_with_contact"] == 1
        and cf["robot_robot"]["contact_force_symmetry"]["status"] == "not_computed"
    )
    assert cf["robot1"]["floor_net_force_peak_n"] == pytest.approx(10.0) and cf["robot2"][
        "floor_net_force_peak_n"
    ] == pytest.approx(50.0)
    assert set(b["not_available"]) == {
        "contact_force_profile",
        "terrain_adaptation",
        "object_displacement_error",
    }
    assert all(v["status"] == "not_available" and v["reason"] for v in b["not_available"].values())
    assert (
        b["source"]["retargeter"] == "gmr"
        and b["source"]["controller"] == "pd"
        and b["source"]["run_id"] == "r1"
        and b["source"]["smplx_stand_in"] is True
        and b["source"]["reference_sha256"]
        and not b["source"]["root_pinned"]
    )
    json.dumps(b)  # the whole block must be JSON


def test_no_fall_means_nothing_is_marked(setup):
    out = write_outcome(setup.tmp / "nofall", setup.d, fall_s=99.0)
    b = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())
    assert b["fall"]["first_fall_time_s"] is None and b["fall"]["first_fall_frame"] is None
    assert (
        not b["interaction"]["hand_gap_cm"]["measured_after_a_fall"]
        and b["interaction"]["hand_gap_cm"]["mark"] is None
    )
    assert "no fall" in b["tracking"]["all_frames_after_a_fall"]


def test_text_shows_fall_time_beside_interaction_metrics_and_marks(setup):
    scn = load_scenario("handshake")
    res = {
        "physics_ib": {
            "pd": IP.physics_block(setup.ref, setup.out, setup.xml, CFG, scn, kin_result())
        }
    }
    text = IP.physics_text([SimpleNamespace(clip_id="999", variant="ib_gmr", result=res)])
    assert (
        "first fall (either robot): 0.100 s" in text
        and "INTERACTION METRICS beside the fall time (first fall 0.100 s" in text
    )
    assert "AFTER A FALL: 8 of 9 window frames" in text and "STAND-IN" in text and "r1" in text
    assert (
        "contact_force_profile: not available:" in text
        and "contact force symmetry: not_computed" in text
    )
    assert IP.physics_text([SimpleNamespace(clip_id="9", variant="x", result={})]) == ""


def test_attach_outcomes_keys_by_controller_and_matches_by_reference(setup):
    from evalkit.adapters.ib_outcome import OUTCOME_SCHEMA  # noqa: F401

    other = write_outcome(setup.tmp / "yahmp_out", setup.d)
    con = sqlite3.connect(other / "run.sqlite3")
    man = json.loads(con.execute("select manifest from run").fetchone()[0])
    man["setup"]["controller"] = {"name": "yahmp", "settings": {}}
    con.execute("update run set manifest = ?", (json.dumps(man),))
    con.commit()
    con.close()
    rec = SimpleNamespace(
        clip_id="999", variant="ib_gmr", profile="anatomical", result=kin_result()
    )
    n = IP.attach_outcomes(
        [rec],
        [setup.ref],
        [(setup.out, setup.xml), (other, setup.xml)],
        lambda p: CFG,
        lambda c: load_scenario("handshake"),
    )
    assert n == 2 and sorted(rec.result["physics_ib"]) == ["pd", "yahmp"]
    text = IP.physics_text([rec])
    assert (
        text.count("PHYSICS  (InteractionBench outcome") == 2
        and "controller yahmp" in text
        and "controller pd" in text
    )
    twice = SimpleNamespace(
        clip_id="999", variant="ib_gmr", profile="anatomical", result=kin_result()
    )
    with pytest.raises(AdapterError, match="two outcomes with the controller"):
        IP.attach_outcomes(
            [twice],
            [setup.ref],
            [(setup.out, setup.xml), (setup.out, setup.xml)],
            lambda p: CFG,
            lambda c: load_scenario("handshake"),
        )


def test_an_outcome_of_another_reference_is_refused(setup):
    stranger = write_outcome(setup.tmp / "stranger", setup.d)
    (stranger / "reference.json").write_text(
        (setup.d / "reference.json").read_text().replace("0.9", "0.8")
    )
    rec = SimpleNamespace(
        clip_id="999", variant="ib_gmr", profile="anatomical", result=kin_result()
    )
    with pytest.raises(AdapterError, match="matches none of the clips"):
        IP.attach_outcomes(
            [rec],
            [setup.ref],
            [(stranger, setup.xml)],
            lambda p: CFG,
            lambda c: load_scenario("handshake"),
        )


# ---------------- coverage: an outcome that ends early is measured on the frames it observed, never
# extended with its last pose ----------------
def test_a_terminated_outcome_is_measured_on_its_observed_frames_only(setup):
    out = write_outcome(
        setup.tmp / "term", setup.d, status="terminated", fall_s=99.0, n_ticks=21
    )  # states up to 0.100 s; the reference runs to 0.334 s
    sim, o, info = IP.physics_clip(setup.ref, out, setup.xml, CFG)
    cov = info["coverage"]
    assert (
        o["status"] == "terminated"
        and sim.n_frames == cov["frames_observed"] == 4
        and cov["frames_total"] == 11
        and not cov["complete"]
    )
    assert (
        info["reference_observed"].n_frames == 4 and cov["max_sample_time_error_ms"] <= 2.5 + 1e-6
    )  # never the 233.7 ms of the last-pose padding
    assert (
        cov["last_sample_s"] == pytest.approx(0.1)
        and "NOT OBSERVED after 0.100 s" in cov["note"]
        and "frames 4..10 have no physics data" in cov["note"]
    )
    b = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())
    it, tr = b["interaction"], b["tracking"]
    assert (
        b["source"]["status"] == "terminated"
        and b["source"]["frames_observed"] == 4
        and b["source"]["kept_frames"] == 11
    )
    assert (
        it["window_frames"] == 9
        and it["window_frames_observed"] == 2
        and it["window_frames_not_observed"] == 7
    )  # window [2, 11): frames 2, 3 observed
    assert len(it["series_cm"]["physics"]) == len(it["series_cm"]["kinematic_reference"]) == 4
    assert "NOT OBSERVED: 7 of 9 window frames" in it["hand_gap_cm"]["not_observed_mark"]
    assert tr["frames_all"] == 4
    pel = b["fall"]["robot1"]["pelvis_m_first_second"]
    assert (
        pel["0.1s"] == pytest.approx(0.9) and pel["0.2s"] is None and pel["1.0s"] is None
    )  # nothing after the end
    text = IP.physics_text(
        [SimpleNamespace(clip_id="999", variant="ib_gmr", result={"physics_ib": {"pd": b}})]
    )
    assert (
        "frames observed 4 of 11" in text
        and "COVERAGE: NOT OBSERVED" in text
        and "status terminated" in text
    )
    json.dumps(b)


def test_a_fall_after_the_last_observed_frame_marks_no_frame(setup):
    out = write_outcome(
        setup.tmp / "late", setup.d, status="terminated", fall_s=0.34
    )  # every kept frame observed (last at 0.334 s), fall at 0.340 s
    b = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())
    assert (
        b["source"]["coverage"]["complete"] and b["source"]["status"] == "terminated"
    )  # the real status, not "completed"
    assert (
        b["fall"]["first_fall_frame"] == 11
        and b["tracking"]["frames_after_first_fall"] == 0
        and "before_first_fall" not in b["tracking"]
    )
    assert (
        "after the last observed frame 10" in b["tracking"]["all_frames_after_a_fall"]
        and b["interaction"]["window_frames_after_first_fall"] == 0
    )


def test_a_gap_in_the_sampled_states_is_refused(setup):
    out = write_outcome(
        setup.tmp / "gap", setup.d, no_state=(0.15, 0.25)
    )  # no state for 100 ms in the middle
    with pytest.raises(AdapterError, match="gap"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)


def test_sampling_coarser_than_the_frames_is_refused(setup):
    out = write_outcome(
        setup.tmp / "coarse", setup.d, state_every=10
    )  # a state every 50 ms, frames every 33 ms
    with pytest.raises(AdapterError, match="coarser"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)


def test_align_samples_rules():
    t_keep = np.arange(11) / 29.97
    al = IP.align_samples(t_keep, np.arange(0, 0.4, 0.005), 29.97)
    assert (
        al["complete"]
        and al["frames_observed"] == 11
        and al["max_sample_time_error_ms"] <= 2.5 + 1e-6
    )
    al = IP.align_samples(t_keep, np.arange(0, 0.1005, 0.005), 29.97)
    assert al["frames_observed"] == 4 and al["observed_until_s"] == pytest.approx(3 / 29.97)
    with pytest.raises(AdapterError, match="fewer than two"):
        IP.align_samples(t_keep, np.array([0.0, 0.005, 0.01]), 29.97)


# ---------------- identity: the outcome must be the run of this reference, model and human
# ----------------
def test_an_outcome_that_recorded_another_reference_is_refused(setup):
    out = write_outcome(
        setup.tmp / "otherref", setup.d, edit=lambda m: m.update(reference_sha256="ee" * 32)
    )  # its own reference.json copy is right
    with pytest.raises(AdapterError, match="manifest says it ran reference"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)
    out = write_outcome(
        setup.tmp / "noref", setup.d, edit=lambda m: m.update(reference_sha256=None)
    )
    with pytest.raises(AdapterError, match="unverified lineage"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)


def test_an_outcome_simulated_with_another_model_is_refused(setup):
    out = write_outcome(
        setup.tmp / "othermodel",
        setup.d,
        edit=lambda m: m["models"]["person2"].update(sha256="ee" * 32),
    )
    with pytest.raises(AdapterError, match="simulated with model bundle"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)
    moved = setup.tmp / "moved" / "g1.xml"
    moved.parent.mkdir()
    moved.write_text(
        setup.xml.read_text().replace(
            '<body name="pelvis" pos="0 0 0.9">', '<body name="pelvis" pos="0 0 1.3">'
        )
    )
    with pytest.raises(AdapterError, match="was converted with bundle"):
        IP.physics_clip(setup.ref, setup.out, moved, CFG)


def test_an_outcome_of_another_human_source_is_refused(setup):
    out = write_outcome(
        setup.tmp / "othersrc", setup.d, edit=lambda m: m.update(source_sha256="ee" * 32)
    )
    with pytest.raises(AdapterError, match="source motion"):
        IP.physics_clip(setup.ref, out, setup.xml, CFG)


def test_a_clip_converted_without_the_bundle_digest_must_be_converted_again(setup):
    import dataclasses

    prov = json.loads(setup.ref.provenance)
    del prov["model"]["bundle_sha256"]
    old = dataclasses.replace(setup.ref, provenance=json.dumps(prov))
    with pytest.raises(AdapterError, match="convert the reference again"):
        IP.physics_clip(old, setup.out, setup.xml, CFG)


# ---------------- contacts: counted from the rows, independently of the net force ----------------
def test_cancelling_contacts_still_count_and_self_contacts_do_not(setup):
    def extra(tick):
        if (
            tick == 100
        ):  # +3 N and -3 N at two different body pairs: net force zero, two inter-actor contacts
            return [
                {
                    "body_a": "person1/left_wrist_yaw_link",
                    "body_b": "person2/right_wrist_yaw_link",
                    "force_on_b": [3.0, 0, 0],
                    "normal": [1, 0, 0],
                    "point": [0, 0, 0],
                },
                {
                    "body_a": "person1/right_wrist_yaw_link",
                    "body_b": "person2/left_wrist_yaw_link",
                    "force_on_b": [-3.0, 0, 0],
                    "normal": [1, 0, 0],
                    "point": [0, 0, 0],
                },
            ]
        if tick == 200:  # robot 1 touching itself, with force: never robot-robot contact
            return [
                {
                    "body_a": "person1/left_knee_link",
                    "body_b": "person1/right_knee_link",
                    "force_on_b": [0, 7.0, 0],
                    "normal": [0, 1, 0],
                    "point": [0, 0, 0],
                }
            ]
        return []

    out = write_outcome(setup.tmp / "cancel", setup.d, rr_contact=False, extra_contacts=extra)
    o = read_outcome(out, ["person1", "person2"])
    assert o["robot_robot_contact_count"][100] == 2 and np.allclose(
        o["robot_robot_net_force"][100], 0.0
    )
    assert (
        o["robot_robot_contact_count"][200] == 0
        and o["self_contact_count"][200].tolist() == [1, 0]
        and np.allclose(o["robot_robot_net_force"][200], 0.0)
    )
    cf = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())[
        "contact_force"
    ]
    rr = cf["robot_robot"]
    assert (
        rr["ticks_with_contact"] == 1
        and rr["contact_rows"] == 2
        and rr["single_contact_force_peak_n"] == pytest.approx(3.0)
    )
    assert (
        rr["contact_force_symmetry"]["status"] == "not_computed"
    )  # not "no robot-robot contact in this run"
    assert (
        cf["robot1"]["robot_robot_net_force_peak_n"] == 0.0
        and cf["robot1"]["ticks_with_self_contact"] == 1
    )
    assert cf["observation"] == "solver_step" and "complete" in cf["count_resolution"]


def test_floor_contact_is_counted_even_when_the_net_floor_force_is_zero(setup):
    def extra(tick):
        return (
            [
                {
                    "body_a": "world",
                    "body_b": "person1/left_ankle_roll_link",
                    "force_on_b": [0, 0, 5.0],
                    "normal": [0, 0, 1],
                    "point": [0, 0, 0],
                },
                {
                    "body_a": "world",
                    "body_b": "person1/right_ankle_roll_link",
                    "force_on_b": [0, 0, -5.0],
                    "normal": [0, 0, 1],
                    "point": [0, 0, 0],
                },
            ]
            if tick == 5
            else []
        )

    o = read_outcome(
        write_outcome(setup.tmp / "floor0", setup.d, fall_s=99.0, extra_contacts=extra),
        ["person1", "person2"],
    )
    assert (
        o["floor_contact_count"][5, 0] == 2
        and np.allclose(o["floor_net_force"][5, 0], 0.0)
        and o["floor_contact_count"][4, 0] == 0
    )


def test_interval_endpoint_contacts_are_declared_lower_bounds(setup):
    out = write_outcome(
        setup.tmp / "endpoint", setup.d, caps={**CAPS, "contact_observation": "interval_endpoint"}
    )
    cf = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())[
        "contact_force"
    ]
    assert (
        cf["observation"] == "interval_endpoint"
        and "lower bounds" in cf["count_resolution"]
        and "not seen" in cf["definition"]
    )


# ---------------- effort: a measurement only where the simulation declares receipts
# ----------------
def test_effort_receipts_none_is_reported_as_not_available(setup):
    out = write_outcome(
        setup.tmp / "noeff",
        setup.d,
        caps={**CAPS, "effort_receipts": "none"},
        efforts=lambda t, a: None,
    )
    b = IP.physics_block(setup.ref, out, setup.xml, CFG, load_scenario("handshake"), kin_result())
    je = b["contact_force"]["joint_effort"]
    assert je["status"] == "not_available" and "effort_receipts: none" in je["reason"]
    assert je["clamped_fraction"] == [None, None] and je["peak_measured_nm"] == [
        None,
        None,
    ]  # never 0 % or 0 N m
    text = IP.physics_text(
        [SimpleNamespace(clip_id="999", variant="ib_gmr", result={"physics_ib": {"pd": b}})]
    )
    assert (
        "joint effort: not available: the simulation declares effort_receipts: none" in text
        and "clamped by the simulation" not in text
    )
    undeclared = write_outcome(
        setup.tmp / "undeclared", setup.d, caps={"contact_observation": "solver_step"}
    )
    assert read_outcome(undeclared, ["person1", "person2"])["effort"]["status"] == "not_available"


def test_inconsistent_effort_receipts_are_refused(setup):
    with pytest.raises(AdapterError, match="declares effort_receipts: none but"):
        read_outcome(
            write_outcome(setup.tmp / "liar", setup.d, caps={**CAPS, "effort_receipts": "none"}),
            ["person1", "person2"],
        )
    gap = write_outcome(
        setup.tmp / "effgap",
        setup.d,
        efforts=lambda t, a: (
            None
            if (t == 7 and a == "person2")
            else {"hip": {"requested": 1.0, "accepted": 1.0, "measured": 1.0}}
        ),
    )
    with pytest.raises(AdapterError, match="per_tick but tick 7"):
        read_outcome(gap, ["person1", "person2"])


def test_a_measured_zero_effort_stays_a_measured_zero(setup):
    out = write_outcome(
        setup.tmp / "zero",
        setup.d,
        efforts=lambda t, a: {"hip": {"requested": 0.0, "accepted": 0.0, "measured": 0.0}},
    )
    e = read_outcome(out, ["person1", "person2"])["effort"]
    assert (
        e["status"] == "available"
        and e["clamped_fraction"] == [0.0, 0.0]
        and e["peak_measured_nm"] == [0.0, 0.0]
        and e["joint_ticks"] == [N_TICKS - 1] * 2
    )
