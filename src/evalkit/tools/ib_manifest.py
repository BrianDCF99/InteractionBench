"""Read the manifest of InteractionBench runs the Brian page may show (see tools/build_ib_data.py).
Paths in it are relative to the manifest.

A run is one clip with one retargeter; it has one reference.json (every outcome folder carries a
byte-identical copy of it) and one or more outcomes
(one per controller). The NAMES of the retargeter and of each controller are read from the saved
metadata (the reference's provenance, the outcome's
manifest), never typed here: the manifest only says where the folders are. Relative paths are
relative to the manifest's own folder.

verify(): the lineage of every run, checked from recorded hashes before anything is built: the
reference targets the model bundle given (and both
actors do), it was retargeted from the import's joint-motion.json, the import receipt describes
that file, and every outcome is a finalized
interactionbench.outcome.sqlite.v3 database whose manifest records this reference, this model
bundle for both actors and (when recorded) this source.
Hashing only: no MuJoCo, nothing written.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from evalkit.adapters.common import AdapterError
from evalkit.adapters.ib import reference_lineage
from evalkit.adapters.ib_outcome import check_identity, read_identity, sqlite_ro_uri

# how a saved id is shown to the reader; an id that is not listed is shown upper-cased
DISPLAY = {"gmr": "GMR", "omni": "OmniRetarget", "pd": "PD", "yahmp": "YAHMP"}


def display(name: str) -> str:
    return DISPLAY.get(name, str(name).upper())


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retargeter_of(reference: Path) -> str:
    doc = json.loads(Path(reference).read_text(encoding="utf-8"))
    name = (((doc.get("provenance") or {}).get("retargeter") or {}).get("identity") or {}).get(
        "name"
    )
    if not name:
        raise SystemExit(f"{reference}: the reference does not record its retargeter")
    return str(name)


def controller_of(outcome: Path) -> str:
    db = Path(outcome) / "run.sqlite3"
    if not db.is_file():
        raise SystemExit(
            f"{outcome}: no run.sqlite3 (an InteractionBench outcome folder "
            "holds run.sqlite3 and reference.json)"
        )
    con = sqlite3.connect(sqlite_ro_uri(db), uri=True)
    try:
        man = json.loads(con.execute("select manifest from run").fetchone()[0])
    finally:
        con.close()
    name = ((man.get("setup") or {}).get("controller") or {}).get("name")
    if not name:
        raise SystemExit(f"{outcome}: the outcome does not record its controller")
    return str(name)


def load(path) -> dict:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"manifest not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"{path}: not JSON ({e})") from e
    missing = [k for k in ("retargeters", "controllers", "runs") if k not in doc]
    if missing:
        raise SystemExit(
            f"{path}: the manifest lacks {missing}; it needs retargeters, "
            "controllers and runs [{clip, retargeter, import, model, outcomes}]"
        )
    base = path.parent
    runs = []
    for r in doc["runs"]:
        lacks = [k for k in ("clip", "retargeter", "import", "model", "outcomes") if k not in r]
        if lacks:
            raise SystemExit(f"{path}: a run lacks {lacks}")
        outcomes = [(base / o).resolve() for o in r["outcomes"]]
        for o in outcomes:
            if not (o / "reference.json").is_file():
                raise SystemExit(
                    f"clip {r['clip']} {r['retargeter']}: {o} has no reference.json "
                    f"(relative paths are relative to {base})"
                )
        refs = {sha256(o / "reference.json") for o in outcomes}
        if len(refs) != 1:
            raise SystemExit(
                f"clip {r['clip']} {r['retargeter']}: its outcomes do not share one reference.json"
            )
        reference = outcomes[0] / "reference.json"
        ret = retargeter_of(reference)
        if ret != r["retargeter"]:
            raise SystemExit(
                f"clip {r['clip']}: the manifest says {r['retargeter']!r}, the "
                f"reference's provenance says {ret!r}"
            )
        ctls = [controller_of(o) for o in outcomes]
        if len(set(ctls)) != len(ctls):
            raise SystemExit(
                f"clip {r['clip']} {ret}: two outcomes with the same controller {ctls}"
            )
        runs.append(
            {
                "clip": str(r["clip"]),
                "retargeter": ret,
                "method": "ib_" + ret,
                "import": (base / r["import"]).resolve(),
                "model": (base / r["model"]).resolve(),
                "reference": reference,
                "outcomes": dict(zip(ctls, outcomes, strict=False)),
            }
        )
    return {
        "retargeters": list(doc["retargeters"]),
        "controllers": list(doc["controllers"]),
        "runs": runs,
        "missing": dict(doc.get("missing") or {}),
        "base": base,
    }


def verify(man: dict) -> list:
    """The lineage of every run of a loaded manifest (see the module docstring); SystemExit naming
    the run on the first mismatch."""
    done = []
    for r in man["runs"]:
        label = f"clip {r['clip']} {r['retargeter']}"
        for p, what in ((r["model"], "model"), (r["import"], "import folder")):
            if not Path(p).exists():
                raise SystemExit(
                    f"{label}: {what} {p} does not exist (relative paths are relative "
                    f"to {man['base']})"
                )
        try:
            lin = reference_lineage(r["reference"], r["model"], r["import"])
            ids = sorted(json.loads(Path(r["reference"]).read_text(encoding="utf-8"))["actors"])
            ref_sha = sha256(r["reference"])
            for _ctl, o in r["outcomes"].items():
                ident = read_identity(o)
                if ident["status"] not in ("completed", "terminated"):
                    raise AdapterError(
                        f"outcome {o}: the trial is not finalized as completed or "
                        f"terminated (status {ident['status']!r})"
                    )
                check_identity(
                    ident,
                    o,
                    reference_sha256=ref_sha,
                    source_sha256=lin["source_sha256"],
                    model_bundle_sha256=lin["model_bundle_sha256"],
                    actor_ids=ids,
                )
        except AdapterError as e:
            raise SystemExit(f"{label}: {e}") from e
        done.append(
            {
                "clip": r["clip"],
                "retargeter": r["retargeter"],
                "model_bundle_sha256": lin["model_bundle_sha256"],
                "source_sha256": lin["source_sha256"],
                "reference_sha256": ref_sha,
                "outcomes": sorted(r["outcomes"]),
            }
        )
    return done
