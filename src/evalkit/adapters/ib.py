"""InteractionBench outputs -> ClipData.

Kinematic part: `reference.json` (`interactionbench.reference.v1`, the retargeter's output, tracks
per actor of full qpos) plus the model it
targets and the import folder (`joint-motion.json`, `import-receipt.json`). Nothing is simulated,
smoothed or snapped to the floor.

Frames and time: the reference samples sit at `times_ns` (the source rate, 59.94 Hz for
InterHuman). The common clip is at the human's
~30 Hz, so an explicit integer stride is used (stride_for), the same rule as the other adapters;
the human joints come from the SAME
import (`joint-motion.json` shares `times_ns` with the reference), strided the same way, so robot
frame i and human frame i are the same instant.
Actors: the two actor ids of the reference, in sorted order, become robot 1 and robot 2 (and human
1 and 2); the mapping is recorded.
Robot positions are MuJoCo FK (body origins) of the qpos on the model that was targeted; qpos is
stored as is (base xyz, wxyz, joints in MJCF order).
The human joints are the 22 SMPL body joints of `joint-motion.json` in the SMPL order, world Z up,
metres, in the same world as the robots.

Lineage (reference_lineage): the inputs are only combined when their recorded identities agree,
never on matching timestamps and actor names alone.
  * model: InteractionBench identifies a model by its BUNDLE digest (model_bundle_sha256: every
    file in the folder of the MJCF, meshes included),
    not by the hash of the XML file. Every actor's `model_sha256` and the provenance `targets` must
    equal the bundle digest of the model given here.
  * human: the reference's `provenance.source.sha256` (the joint-motion.json it was retargeted
    from) must equal the hash of the import's
    joint-motion.json; the import receipt must list that same hash among its outputs; when the
    reference records the receipt's own hash it must match.
  A missing identity is refused as unverified lineage, a different one as a mismatch. Both raise
  AdapterError.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..schema import ClipData
from . import fk
from .common import AdapterError, stride_for, stride_indices

REFERENCE_SCHEMA = "interactionbench.reference.v1"
JOINT_MOTION_SCHEMA = "interactionbench.joint-motion.v1"
JOINT_MOTION_NAME, RECEIPT_NAME = "joint-motion.json", "import-receipt.json"
SMPL22 = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
STAND_IN_MARK = (
    "stand-in"  # the receipt's addon name says "STAND-IN: ..." when the Blender step was replaced
)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_bundle_sha256(entrypoint) -> tuple[str, int]:
    """(digest, number of files) of the model bundle the way InteractionBench fingerprints a model
    (interactionbench.files.directory_hash at
    c5a12fa): sha256 of the canonical JSON {"entrypoint": <file name>, "files": {<posix path
    relative to the folder>: sha256 of the file}}
    over every file below the folder of the entrypoint. This is NOT the hash of the XML file alone.
    Symlinks are refused, as InteractionBench does."""
    entrypoint = Path(entrypoint)
    if not entrypoint.is_file():
        raise AdapterError(f"model {entrypoint}: no such file")
    root = entrypoint.parent
    members = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise AdapterError(
                f"model bundle {root} contains a symlink ({path}); "
                "InteractionBench refuses those, so its digest is undefined"
            )
        if path.is_file():
            members[path.relative_to(root).as_posix()] = sha256_file(path)
    payload = json.dumps(
        {"entrypoint": entrypoint.name, "files": members},
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest(), len(members)


def _is_digest(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def reference_lineage(reference, model_xml, import_dir) -> dict:
    """Check that reference.json, the model and the import folder belong together (see the module
    docstring). Reads and hashes files only
    (no MuJoCo), so a build can run it before writing anything. Returns the verified identities;
    raises AdapterError otherwise."""
    reference, model_xml, import_dir = Path(reference), Path(model_xml), Path(import_dir)
    doc = _read_json(reference, "reference")
    actors = doc.get("actors") if isinstance(doc.get("actors"), dict) else {}
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    bundle, n_files = model_bundle_sha256(model_xml)
    hint = (
        "pass the model folder the reference was prepared with (the "
        f"bundle is every file in {model_xml.parent}, so an extra file "
        "such as "
        ".DS_Store or a changed mesh also changes it)"
    )
    for a in sorted(actors):
        got = (actors[a] or {}).get("model_sha256")
        if not _is_digest(got):
            raise AdapterError(
                f"{reference}: actor {a!r} records no model bundle digest "
                "(model_sha256); the model it targets cannot be verified"
            )
        if got != bundle:
            raise AdapterError(
                f"{reference}: actor {a!r} targets model bundle {got[:16]}, but "
                f"{model_xml} is bundle {bundle[:16]} ({n_files} files); {hint}"
            )
    targets = prov.get("targets")
    if targets is not None:
        if not isinstance(targets, dict) or sorted(targets) != sorted(actors):
            raise AdapterError(
                f"{reference}: provenance targets name actors "
                f"{sorted(targets) if isinstance(targets, dict) else targets}, "
                f"the reference has {sorted(actors)}"
            )
        for a, got in targets.items():
            if got != bundle:
                raise AdapterError(
                    f"{reference}: provenance says actor {a!r} targets model bundle "
                    f"{str(got)[:16]}, but {model_xml} is bundle {bundle[:16]}; {hint}"
                )
    jm_path, rc_path = import_dir / JOINT_MOTION_NAME, import_dir / RECEIPT_NAME
    for p in (jm_path, rc_path):
        if not p.is_file():
            raise AdapterError(f"import folder {import_dir}: no {p.name}")
    jm_sha, rc_sha = sha256_file(jm_path), sha256_file(rc_path)
    source = prov.get("source") if isinstance(prov.get("source"), dict) else {}
    if not _is_digest(source.get("sha256")):
        raise AdapterError(
            f"{reference}: its provenance records no source sha256, so "
            f"nothing ties it to {jm_path} (unverified lineage); "
            "use a reference written by `interactionbench prepare` from this import"
        )
    if source["sha256"] != jm_sha:
        raise AdapterError(
            f"{reference}: it was retargeted from source "
            f"{source['sha256'][:16]}, but {jm_path} is {jm_sha[:16]}: "
            "the human motion is not the one this reference came from; pass "
            "the import folder it was prepared from"
        )
    receipt = _read_json(rc_path, "import receipt")
    outputs = receipt.get("outputs")
    entry = outputs.get(JOINT_MOTION_NAME) if isinstance(outputs, dict) else None
    if not isinstance(entry, dict) or not _is_digest(entry.get("sha256")):
        raise AdapterError(
            f"{rc_path}: the receipt lists no sha256 for {JOINT_MOTION_NAME} "
            "among its outputs; the import cannot be verified (unverified lineage)"
        )
    if entry["sha256"] != jm_sha:
        raise AdapterError(
            f"{rc_path}: the receipt describes {JOINT_MOTION_NAME} "
            f"{entry['sha256'][:16]}, but the file is {jm_sha[:16]}: "
            "the motion was changed after import, so the receipt (and its "
            "stand-in flag) does not describe it"
        )
    lin = source.get("import")
    if lin is not None:
        if not isinstance(lin, dict) or lin.get("status") != "matched":
            raise AdapterError(
                f"{reference}: its import lineage status is "
                f"{(lin or {}).get('status') if isinstance(lin, dict) else lin!r}, "
                "not 'matched' (unverified lineage)"
            )
        if lin.get("receipt_sha256") != rc_sha:
            raise AdapterError(
                f"{reference}: it records import receipt "
                f"{str(lin.get('receipt_sha256'))[:16]}, but {rc_path} is "
                f"{rc_sha[:16]}: a different import"
            )
    return {
        "status": "verified",
        "model_bundle_sha256": bundle,
        "model_bundle_files": n_files,
        "model_xml_sha256": sha256_file(model_xml),
        "source_sha256": jm_sha,
        "receipt_sha256": rc_sha,
        "receipt_recorded_by_reference": lin is not None,
        "checks": [
            "every actor's model_sha256 and the provenance targets equal the "
            "bundle digest of the given model",
            "provenance.source.sha256 equals the import's joint-motion.json",
            "the import receipt lists that joint-motion.json hash among its outputs",
        ]
        + (
            ["the reference's recorded import receipt hash equals the receipt in the import folder"]
            if lin is not None
            else []
        ),
    }


def _read_json(path, what: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AdapterError(f"cannot read {what} {path}: {e}") from e
    if not isinstance(d, dict):
        raise AdapterError(f"{what} {path}: expected a JSON object")
    return d


def read_reference(path) -> dict:
    """Validated reference: {'times_ns': int array, 'actors': {id: qpos (T, nq)}, 'provenance':
    dict}. Exactly two actors."""
    d = _read_json(path, "reference")
    if d.get("schema") != REFERENCE_SCHEMA:
        raise AdapterError(f"{path}: schema {d.get('schema')!r}, expected {REFERENCE_SCHEMA!r}")
    times = np.asarray(d.get("times_ns"), dtype=np.int64)
    if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise AdapterError(
            f"{path}: times_ns must be a strictly increasing list of at least 2 integers"
        )
    actors = d.get("actors")
    if not isinstance(actors, dict) or len(actors) != 2:
        raise AdapterError(
            f"{path}: expected exactly two actors, got "
            f"{None if not isinstance(actors, dict) else sorted(actors)}"
        )
    out = {}
    for a in sorted(actors):
        q = np.asarray(actors[a].get("qpos"), dtype=np.float64)
        if q.ndim != 2 or q.shape[0] != len(times) or not np.isfinite(q).all():
            raise AdapterError(
                f"{path}: actor {a!r} qpos must be finite with {len(times)} rows, got {q.shape}"
            )
        out[a] = q
    return {
        "times_ns": times,
        "actors": out,
        "provenance": d.get("provenance") or {},
        "model_sha256": {a: actors[a].get("model_sha256") for a in sorted(actors)},
    }


def read_human(import_dir, actor_ids, times_ns) -> dict:
    """The 22 SMPL joints of each actor from joint-motion.json: {id: (T,22,3)}. Times must equal
    the reference's."""
    d = _read_json(Path(import_dir) / "joint-motion.json", "joint motion")
    if d.get("schema") != JOINT_MOTION_SCHEMA:
        raise AdapterError(
            f"joint-motion.json: schema {d.get('schema')!r}, expected {JOINT_MOTION_SCHEMA!r}"
        )
    if not np.array_equal(np.asarray(d.get("times_ns"), dtype=np.int64), times_ns):
        raise AdapterError(
            "joint-motion.json times_ns differ from the reference's: the two "
            "do not describe the same frames"
        )
    got = d.get("actors") or {}
    if sorted(got) != sorted(actor_ids):
        raise AdapterError(
            f"joint-motion.json actors {sorted(got)} differ from the "
            f"reference's {sorted(actor_ids)}"
        )
    out = {}
    for a in actor_ids:
        if tuple(got[a].get("joints", ())) != SMPL22:
            raise AdapterError(
                f"joint-motion.json: actor {a!r} joints are not the 22 SMPL body "
                "joints in SMPL order"
            )
        p = np.asarray(got[a]["positions"], dtype=np.float64)
        if p.shape != (len(times_ns), 22, 3) or not np.isfinite(p).all():
            raise AdapterError(f"joint-motion.json: actor {a!r} positions have shape {p.shape}")
        out[a] = p
    return out


def human_import(receipt: dict) -> dict:
    """How the human motion was extracted, as far as the import receipt records it. Three cases,
    never guessed:
      stand_in  the receipt marks the SMPL-X step as replaced ("stand-in" in the add-on's name /
      module or in its blender record): stand_in True,
                the results are provisional;
      recorded  the receipt names the add-on (`addon.module`, as `interactionbench import-motion`
      writes it, or `addon.name`) and does not mark it
                a stand-in: stand_in False. This says what the receipt NAMES; it is not a check
                that the licensed add-on was used, so it is never
                called final;
      unknown   the receipt names no add-on: stand_in None (not False), shown as unknown.
    Returns {kind, stand_in, tool (name and version as recorded, or None), label (short, for a
    page)}."""
    addon = receipt.get("addon") if isinstance(receipt.get("addon"), dict) else {}
    blender = receipt.get("blender") if isinstance(receipt.get("blender"), dict) else {}
    name = next(
        (
            str(addon[k]).strip()
            for k in ("name", "module")
            if isinstance(addon.get(k), str) and addon[k].strip()
        ),
        "",
    )
    version = addon.get("version")
    version = (
        ".".join(map(str, version))
        if isinstance(version, (list, tuple))
        else (str(version) if version not in (None, "") else "")
    )
    tool = (name + (" " + version if version else "")) or None
    if (
        any(STAND_IN_MARK in str(addon.get(k, "")).lower() for k in ("name", "module"))
        or STAND_IN_MARK in json.dumps(blender).lower()
    ):
        return {
            "kind": "stand_in",
            "stand_in": True,
            "tool": tool,
            "label": "human: stand-in SMPL-X extraction (python smplx, not the "
            "Blender add-on), provisional",
        }
    if name:
        return {
            "kind": "recorded",
            "stand_in": False,
            "tool": tool,
            "label": f"human: SMPL-X import by {tool} (as named in its import receipt)",
        }
    return {
        "kind": "unknown",
        "stand_in": None,
        "tool": None,
        "label": "human: import tool not recorded in its import receipt (unknown)",
    }


def read_receipt(import_dir) -> dict:
    """What the import receipt says about the extraction step; `stand_in` is True when the Blender
    step was replaced, False when the receipt names
    an add-on without marking it a stand-in, None when it names none (human_import)."""
    path = Path(import_dir) / "import-receipt.json"
    r = _read_json(path, "import receipt")
    human = human_import(r)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "addon": r.get("addon") or {},
        "blender": r.get("blender"),
        "source": r.get("source"),
        "stand_in": human["stand_in"],
        "human": human,
    }


def _link_positions(model, q, cfg):
    base = tuple(cfg.emit_links) or fk.body_names(model)
    return fk.fk_links(model, q, base, dict(cfg.body_aliases), dict(cfg.derived_links))


def convert_reference(
    reference, model_xml, import_dir, cfg, *, clip_id, method, human_fps: float = 30.0
) -> ClipData:
    """reference.json -> ClipData(source='reference'). See the module docstring."""
    ref = read_reference(reference)
    lineage = reference_lineage(
        reference, model_xml, import_dir
    )  # before anything is computed: refuse inputs that do not belong together
    ids = sorted(ref["actors"])
    times = ref["times_ns"]
    steps = np.diff(times)
    if steps.max() - steps.min() > 2:
        raise AdapterError(
            f"reference times_ns are not evenly spaced (steps {steps.min()}..{steps.max()} ns)"
        )
    fps = 1e9 / float(np.median(steps))
    st = stride_for(fps, human_fps)
    idx = stride_indices(len(times), st["stride"])
    human = read_human(import_dir, ids, times)
    model = fk.load_model(str(model_xml))
    q = {a: ref["actors"][a][idx] for a in ids}
    pos, names = zip(*[_link_positions(model, q[a], cfg) for a in ids], strict=False)
    sole = (
        [fk.foot_sole_z(model, q[a], cfg.foot_links) for a in ids]
        if cfg.foot_links
        else [None, None]
    )
    receipt = read_receipt(import_dir)
    prov = {
        "adapter": "evalkit.adapters.ib.convert_reference",
        "kind": "kinematic reference",
        "reference": {
            "path": str(reference),
            "sha256": sha256_file(reference),
            "provenance": ref["provenance"],
        },
        # sha256 is the XML file alone; bundle_sha256 is InteractionBench's model identity (every
        # file of the model folder)
        "model": {
            "path": str(model_xml),
            "sha256": lineage["model_xml_sha256"],
            "bundle_sha256": lineage["model_bundle_sha256"],
            "bundle_files": lineage["model_bundle_files"],
        },
        "import": {
            "dir": str(import_dir),
            "joint_motion_sha256": lineage["source_sha256"],
            "receipt_sha256": receipt["sha256"],
            "addon": receipt["addon"],
            "blender": receipt["blender"],
        },
        "lineage": lineage,
        "smplx_stand_in": receipt[
            "stand_in"
        ],  # True / False / None = the receipt does not say (human_import)
        "smplx_stand_in_note": (
            "the import used the python smplx package in place of the SMPL-X "
            "Blender add-on (see the receipt)"
            if receipt["stand_in"]
            else None
        ),
        "human_import": receipt["human"],
        "actor_map": {"robot1": ids[0], "robot2": ids[1], "human1": ids[0], "human2": ids[1]},
        "robot_fps_native": fps,
        "robot_frames_native": int(len(times)),
        **st,
        "resample": f"stride {st['stride']}: output frame i = native frame i*{st['stride']}"
        if st["stride"] > 1
        else "none",
        "robot_frames_used": {"first": int(idx[0]), "last": int(idx[-1]), "n": int(len(idx))},
        "frame0_mapping": "robot and human come from the same import and share times_ns: "
        "output frame i is the same instant for both",
        "human_fps_declared": human_fps,
        "human_source": {"file": "joint-motion.json", "joints": list(SMPL22)},
        "fk": "mujoco mj_kinematics, body origins (xpos)",
        "link_names_source": "config emit_links"
        if cfg.emit_links
        else "all MJCF bodies except the helper bodies",
        "derived_links": {
            k: {"parent": v["parent"], "offset_m": list(v["offset_m"])}
            for k, v in cfg.derived_links.items()
        },
        "sole_z": (
            "per frame: lowest collision-sphere bottom of each foot body"
            if sole[0] is not None
            else None
        ),
        "floor_height_m": 0.0,
        "floor_snap": "none",
        "smoothing": "none",
        "warnings": [],
    }
    return ClipData(
        fps=st["output_fps"],
        link_names=names[0],
        pos_r1=pos[0],
        pos_r2=pos[1],
        sole_z_r1=sole[0],
        sole_z_r2=sole[1],
        qpos_r1=q[ids[0]],
        qpos_r2=q[ids[1]],
        pos_h1=human[ids[0]][idx],
        pos_h2=human[ids[1]][idx],
        clip_id=str(clip_id),
        method=method,
        robot=cfg.robot,
        source="reference",
        provenance=json.dumps(prov),
    )


def report_lines(clip) -> list:
    """Plain-text lines for the top of a report: which InteractionBench run this is, its hashes,
    and the stand-in warning. [] for other clips."""
    prov = json.loads(clip.provenance) if clip.provenance else {}
    if not str(prov.get("adapter", "")).startswith("evalkit.adapters.ib"):
        return []
    ident = (
        ((prov.get("reference") or {}).get("provenance") or {})
        .get("retargeter", {})
        .get("identity", {})
    )

    def sha(h):
        return (h or "")[:16]

    out = [
        f"INTERACTIONBENCH RUN {clip.clip_id}/{clip.method}: "
        f"{prov['kind']}; retargeter {ident.get('name', '?')} "
        f"({(ident.get('distribution') or {}).get('name', '?')} "
        f"{(ident.get('distribution') or {}).get('version', '?')})"
        + (f"; outcome run id {prov['outcome']['run_id']}" if prov.get("outcome") else ""),
        f"  sha256: reference {sha(prov['reference']['sha256'])}, model "
        f"bundle {sha(prov['model'].get('bundle_sha256')) or 'not recorded'} "
        f"(XML file {sha(prov['model']['sha256'])}), "
        f"joint-motion {sha(prov['import']['joint_motion_sha256'])}, "
        f"import receipt {sha(prov['import']['receipt_sha256'])}"
        + (f", outcome database {sha(prov['outcome']['sha256'])}" if prov.get("outcome") else ""),
    ]
    if prov.get("smplx_stand_in"):
        out.append(
            "  WARNING SMPL-X STAND-IN: "
            + prov["smplx_stand_in_note"]
            + ". Not the licensed Blender add-on; results are provisional until redone with it."
        )
    return out
