"""InteractionBench outcome (`run.sqlite3`, schema interactionbench.outcome.sqlite.v3) -> physics
evidence. Read-only; nothing is simulated.

What is read (CONFIRMED in InteractionBench docs/evaluation.md and outcomes.py):
  table `run`  : manifest, result (status), timing, as JSON
  table `step` : one row per tick; `state` (only on sampled ticks: time_s, per actor configuration
  (qpos), body_poses), `contacts`
                 (every tick: body_a, body_b, point, normal, force_on_b in newtons, world frame;
                 bodies are `<actor>/<body>`, `world`, `scene:<id>`),
                 `efforts` (requested / accepted / measured joint effort, N m). Tick 0 is the reset
                 row and has no efforts.
Time of tick t is t * timestep_ns. What one row's contacts cover is the simulation's declared
capability `contact_observation`:
  solver_step       every solver step is one tick, so each row holds every contact of that step;
  interval_endpoint contacts are read once, after the last substep of the tick, so a contact that
  starts and ends between two tick
                    endpoints is not seen: counts are lower bounds.

Contacts are COUNTED while the rows are read, separately from the forces: a tick has inter-actor
contact when at least one row joins a body
of one actor to a body of the other, whatever the forces add up to (+3 N and -3 N at two body pairs
are two contacts, net force zero).
A contact between two bodies of the same actor (self-contact) is counted on its own and never as
inter-actor contact.
Net forces are kept as their own, separately named measurements: per actor and tick the vector sum
of the forces on its bodies, split by
what touches it (the floor `world`, the other actor, a scene object). force_on_b acts on body B;
the opposite force acts on body A.

Joint effort is a measurement only when the simulation declares `effort_receipts: per_tick` (then
every transition tick must carry a receipt
for every actor, else the outcome is refused as inconsistent). With `effort_receipts: none`, or no
declaration, effort is reported as not
available with the reason, never as 0 N m or 0 % clamped.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .common import AdapterError

OUTCOME_SCHEMA = "interactionbench.outcome.sqlite.v3"
TORSO_WORDS = (
    "pelvis",
    "torso",
)  # InteractionBench's own fall diagnostic: pelvis or torso touching the floor
CONTACT_RESOLUTION = {
    "solver_step": "every solver step is one tick: each row holds every contact of "
    "that step, so the counts are complete",
    "interval_endpoint": "contacts are read once at the end of each tick: a contact that "
    "starts and ends between two tick endpoints is not seen, "
    "so the counts are lower bounds",
}


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sqlite_ro_uri(db_path) -> str:
    """A read-only, immutable SQLite URI for a file path on any platform: forward slashes, a
    leading '/' before a Windows drive letter, and
    percent-escapes for characters that end or escape a URI path ('?', '#', '%', spaces...)."""
    p = Path(db_path).resolve().as_posix()
    return (
        "file:" + ("" if p.startswith("/") else "/") + quote(p, safe="/:") + "?mode=ro&immutable=1"
    )


def _connect(db_path: Path):
    return sqlite3.connect(sqlite_ro_uri(db_path), uri=True)


def read_identity(run_dir) -> dict:
    """The identities an outcome records about its inputs (manifest only, no step rows): status,
    schema, the reference / source hashes, the
    model bundle digest per actor, controller. Cheap; used by the build checks before anything is
    written."""
    db_path = Path(run_dir) / "run.sqlite3"
    if not db_path.is_file():
        raise AdapterError(f"{run_dir}: no run.sqlite3")
    con = _connect(db_path)
    try:
        row = con.execute("select manifest, result from run where id = 1").fetchone()
    except sqlite3.DatabaseError as e:
        raise AdapterError(f"{db_path}: not a readable outcome database ({e})") from e
    finally:
        con.close()
    if row is None:
        raise AdapterError(f"{db_path}: no run row")
    manifest = json.loads(row[0])
    result = json.loads(row[1]) if row[1] else None
    models = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
    return {
        "schema": manifest.get("schema"),
        "run_id": manifest.get("run_id"),
        "status": None if result is None else result.get("status"),
        "reference_sha256": manifest.get("reference_sha256"),
        "source_sha256": manifest.get("source_sha256"),
        "model_sha256": {a: (m or {}).get("sha256") for a, m in models.items()},
        "controller": ((manifest.get("setup") or {}).get("controller") or {}).get("name"),
    }


def check_identity(
    ident: dict,
    run_dir,
    *,
    reference_sha256: str,
    source_sha256: str | None,
    model_bundle_sha256: str,
    actor_ids,
) -> None:
    """Refuse an outcome whose recorded identities do not match the inputs it is combined with
    (AdapterError). The database schema must be
    OUTCOME_SCHEMA (checked here, at the identity boundary every caller shares, so a build's checks
    refuse it before anything is written, not
    read_outcome later). A missing recorded reference or model digest is refused as unverified; the
    source hash is checked when the outcome records
    one (a setup that gave a reference directly has none, and the reference itself was then checked
    against the import)."""
    where = f"outcome {run_dir}"
    if ident.get("schema") != OUTCOME_SCHEMA:
        raise AdapterError(
            f"{where}: its database schema is {ident.get('schema')!r}; this "
            f"evaluator reads {OUTCOME_SCHEMA!r} only"
        )
    if ident.get("reference_sha256") is None:
        raise AdapterError(
            f"{where}: its manifest records no reference_sha256, so it cannot "
            "be tied to a reference (unverified lineage)"
        )
    if ident["reference_sha256"] != reference_sha256:
        raise AdapterError(
            f"{where}: its manifest says it ran reference "
            f"{ident['reference_sha256'][:16]}, but the "
            f"reference given is {reference_sha256[:16]}: "
            "the reference.json beside the database is not the one this run "
            "used, or the outcome belongs to another clip"
        )
    if (
        ident.get("source_sha256") is not None
        and source_sha256 is not None
        and ident["source_sha256"] != source_sha256
    ):
        raise AdapterError(
            f"{where}: its manifest says the source motion was "
            f"{ident['source_sha256'][:16]}, but the human motion given is {source_sha256[:16]}"
        )
    for a in actor_ids:
        got = ident.get("model_sha256", {}).get(a)
        if got is None:
            raise AdapterError(
                f"{where}: its manifest records no model bundle digest for actor "
                f"{a!r} (unverified lineage)"
            )
        if got != model_bundle_sha256:
            raise AdapterError(
                f"{where}: actor {a!r} was simulated with model bundle "
                f"{got[:16]}, but the model given is bundle {model_bundle_sha256[:16]}; "
                "pass the model folder the run used"
            )


def _effort(cap, rows, ids, models) -> dict:
    """Effort receipts of the transition ticks (tick >= 1), gated on the declared capability. See
    the module docstring."""
    n_trans = max(len(rows) - 1, 0)
    per_tick = [json.loads(r[3]) if r[3] else {} for r in rows[1:]]
    present = [[bool(e.get(a) or {}) for a in ids] for e in per_tick]
    with_receipts = [int(sum(p[k] for p in present)) for k in range(len(ids))]
    base = {"capability": cap, "transition_ticks": n_trans, "ticks_with_receipts": with_receipts}
    if cap == "none":
        if any(with_receipts):
            raise AdapterError(
                "the outcome declares effort_receipts: none but "
                f"{sum(with_receipts)} actor-ticks carry effort receipts "
                "(inconsistent outcome)"
            )
        return {
            **base,
            "status": "not_available",
            "reason": "the simulation declares effort_receipts: none (it exposes no "
            "actuator effort)",
            "clamped_fraction": [None] * len(ids),
            "peak_measured_nm": [None] * len(ids),
            "joint_ticks": [0] * len(ids),
        }
    if cap != "per_tick":
        return {
            **base,
            "status": "not_available",
            "reason": f"the outcome does not declare effort_receipts (got {cap!r}); "
            f"receipts were found on {with_receipts} transition ticks but "
            "their coverage is not stated",
            "clamped_fraction": [None] * len(ids),
            "peak_measured_nm": [None] * len(ids),
            "joint_ticks": [0] * len(ids),
        }
    clamped, joint_ticks, peak = (
        np.zeros(len(ids)),
        np.zeros(len(ids), dtype=np.int64),
        np.zeros(len(ids)),
    )
    for t, e in enumerate(per_tick, start=1):
        for k, a in enumerate(ids):
            got = e.get(a) or {}
            expected = set((models.get(a) or {}).get("joints") or {})
            if not got or (expected and set(got) != expected):
                raise AdapterError(
                    f"the outcome declares effort_receipts: per_tick but tick {t} has "
                    f"receipts for {len(got)} joints of {a!r}"
                    + (f" (its model lists {len(expected)})" if expected else "")
                    + " (inconsistent outcome)"
                )
            for rec in got.values():
                joint_ticks[k] += 1
                if abs(rec["accepted"] - rec["requested"]) > 1e-9:
                    clamped[k] += 1
                peak[k] = max(peak[k], abs(rec["measured"]))
    return {
        **base,
        "status": "available",
        "reason": None,
        "clamped_fraction": (clamped / np.maximum(joint_ticks, 1)).tolist(),
        "peak_measured_nm": peak.tolist(),
        "joint_ticks": joint_ticks.tolist(),
    }


def read_outcome(run_dir, actor_ids) -> dict:
    """Everything the physics section needs from one outcome folder. `actor_ids`: the two actor
    ids, in robot 1 / robot 2 order."""
    run_dir = Path(run_dir)
    db_path = run_dir / "run.sqlite3"
    if not db_path.is_file():
        raise AdapterError(f"{run_dir}: no run.sqlite3")
    con = _connect(db_path)
    try:
        man_text, res_text = con.execute("select manifest, result from run where id = 1").fetchone()
        manifest = json.loads(man_text)
        result = json.loads(res_text) if res_text else None
        if manifest.get("schema") != OUTCOME_SCHEMA:
            raise AdapterError(
                f"{db_path}: schema {manifest.get('schema')!r}, expected {OUTCOME_SCHEMA!r}"
            )
        if result is None or result.get("status") not in ("completed", "terminated"):
            raise AdapterError(
                f"{db_path}: the trial is not finalized as completed or "
                f"terminated (status {None if result is None else result.get('status')!r})"
            )
        dt_ns = int(manifest["timestep_ns"])
        ids = list(actor_ids)
        models = manifest.get("models") or {}
        if sorted(models) != sorted(ids):
            raise AdapterError(
                f"{db_path}: actors {sorted(models)} differ from the reference's {sorted(ids)}"
            )
        rows = con.execute(
            "select tick, state, contacts, efforts from step order by tick"
        ).fetchall()
    finally:
        con.close()
    n = len(rows)
    ticks = np.array([r[0] for r in rows], dtype=np.int64)
    if n < 2 or not np.array_equal(ticks, np.arange(n)):
        raise AdapterError(f"{db_path}: step rows are not the ticks 0..{n - 1} in order")
    caps = (manifest.get("simulation") or {}).get("capabilities") or {}
    floor, other, scene = (np.zeros((n, 2, 3)) for _ in range(3))  # NET forces (vector sums), N
    floor_n, scene_n, self_n = (
        np.zeros((n, 2), dtype=np.int64) for _ in range(3)
    )  # contact rows per actor and tick
    rr_n = np.zeros(n, dtype=np.int64)  # inter-actor contact rows per tick
    rr_max = np.zeros(n)  # largest single inter-actor contact force per tick, N
    torso_floor = np.zeros((n, 2))
    s_idx, s_time, s_conf, s_pelvis = [], [], [], []
    actor_of = {a: k for k, a in enumerate(ids)}
    for i, (_tick, state, contacts, _efforts) in enumerate(rows):
        for c in json.loads(contacts):
            f = np.asarray(c["force_on_b"], dtype=np.float64)
            (oa, _, na), (ob, _, nb) = c["body_a"].partition("/"), c["body_b"].partition("/")
            ka, kb = actor_of.get(oa) if na else None, actor_of.get(ob) if nb else None
            if ka is not None and kb is not None:
                if (
                    ka == kb
                ):  # self-contact: never inter-actor; its pair of forces cancel on the actor
                    self_n[i, ka] += 1
                    continue
                rr_n[i] += 1
                other[i, kb] += f
                other[i, ka] -= f
                rr_max[i] = max(rr_max[i], float(np.linalg.norm(f)))
                continue
            for k, sign, name, other_body in (
                (kb, 1.0, nb, c["body_a"]),
                (ka, -1.0, na, c["body_b"]),
            ):
                if k is None:
                    continue
                if other_body == "world":
                    floor[i, k] += sign * f
                    floor_n[i, k] += 1
                    if any(w in name for w in TORSO_WORDS):
                        torso_floor[i, k] = max(torso_floor[i, k], float(np.linalg.norm(f)))
                else:
                    scene[i, k] += sign * f
                    scene_n[i, k] += 1
        if state is not None:
            s = json.loads(state)
            s_idx.append(i)
            s_time.append(float(s["time_s"]))
            s_conf.append([s["actors"][a]["configuration"] for a in ids])
            s_pelvis.append([s["actors"][a]["body_poses"]["pelvis"][:3] for a in ids])
    if len(s_idx) < 2:
        raise AdapterError(f"{db_path}: fewer than two sampled states")
    obs = caps.get("contact_observation")
    return {
        "run_id": manifest.get("run_id"),
        "dir": str(run_dir),
        "database_sha256": _sha(db_path),
        "schema": manifest["schema"],
        "status": result["status"],
        "result": result,
        "timestep_ns": dt_ns,
        "n_ticks": n,
        "duration_s": float((n - 1) * dt_ns / 1e9),
        "setup_sha256": manifest.get("setup_sha256"),
        "reference_sha256_manifest": manifest.get("reference_sha256"),
        "source_sha256_manifest": manifest.get("source_sha256"),
        "model_sha256_manifest": {a: (models.get(a) or {}).get("sha256") for a in ids},
        "controller": (manifest.get("setup") or {}).get("controller"),
        "simulation_capabilities": caps,
        "interactionbench_version": manifest.get("interactionbench_version"),
        "contact_observation": obs,
        "contact_count_resolution": CONTACT_RESOLUTION.get(
            obs,
            f"contact_observation {obs!r} is not a declared value: "
            "how complete the counts are is unknown",
        ),
        "tick_time_s": ticks * dt_ns / 1e9,
        "floor_net_force": floor,
        "robot_robot_net_force": other,
        "scene_net_force": scene,
        "torso_floor_force": torso_floor,
        "floor_contact_count": floor_n,
        "scene_contact_count": scene_n,
        "self_contact_count": self_n,
        "robot_robot_contact_count": rr_n,
        "robot_robot_contact_force_max": rr_max,
        "effort": _effort(caps.get("effort_receipts"), rows, ids, models),
        "sample_ticks": np.array(s_idx),
        "sample_time_s": np.array(s_time),
        "sample_configuration": np.array(s_conf),
        "sample_pelvis": np.array(s_pelvis),
    }
