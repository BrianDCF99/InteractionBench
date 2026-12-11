"""Data for the Library page: the interaction types, the clips of each and where the clips come
from. Read-only except `add_user_type`.

Shipped types: configs/interaction_types.yaml (never written). Your types:
configs/user/interaction_types.yaml, each with a copy of
the scenario it was based on in configs/user/scenarios/<id>.yaml. configs/user/ is gitignored."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .keypoints import ROLES
from .resources import CONFIG_DIR
from .resources import user_dir as default_user_dir
from .scenarios.scenario import BUILTIN_DIR, load_clip_defaults, scenario_from_dict

TYPES_CONFIG = CONFIG_DIR / "interaction_types.yaml"
# Your types are written outside the installed package: EVALKIT_USER_DIR or ./configs/user
# (resources.user_dir()).
# None means "resolve resources.user_dir() when called", so a server or test can pass or patch its
# own folder.
USER_DIR = None
USER_HEADER = (
    "# Your interaction types, written by the Library page. Local to "
    "this machine (configs/user/ is gitignored).\nuser_types:\n"
)
MAX_ID, MAX_NAME = 40, 60  # the page checks the same limits (js/25_library.js)


def type_id(name: str) -> str:
    """'Handshake, formal' -> 'handshake_formal' (the page uses the same rule)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def copy_scenario(text: str, new_id: str, base_id: str) -> str:
    out, n = re.subn(r"^name:.*$", f"name: {new_id}", text, count=1, flags=re.M)
    if n != 1:
        raise ValueError(f"{base_id}.yaml has no top-level name: line")
    return (
        f"# Copied from {base_id} by the Library page. Edit freely: the "
        f"shipped {base_id}.yaml is unchanged.\n" + out
    )


def user_file_text(users: list) -> str:
    return USER_HEADER + "".join(
        f"  - {json.dumps(u, ensure_ascii=False, separators=(',', ':'))}\n" for u in users
    )


def _user_types(user_dir) -> list:
    f = Path(user_dir or USER_DIR or default_user_dir()) / "interaction_types.yaml"
    return (
        ((yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("user_types") or [])
        if f.exists()
        else []
    )


def library_data(types_path=None, clips_path=None, user_dir=None) -> dict:
    """{'types': [...], 'sources': [...], 'roles': [...]}. A type is {id, name, also_known_as,
    stub, based_on, scenario, doc, clips: [{clip, source}]}:
    shipped types first, then yours. `scenario` is the scenario YAML text (what a new type is
    copied from) and `doc` the same parsed;
    both are None for a stub. `roles` are the body parts a contact pair can name (plus 'torso' on
    the partner side)."""
    name = Path(types_path or TYPES_CONFIG).name
    cfg = yaml.safe_load(Path(types_path or TYPES_CONFIG).read_text(encoding="utf-8"))
    defaults = [
        {"also_known_as": [], "stub": False, "based_on": None, **t} for t in cfg["default_types"]
    ]
    for t in defaults:
        f = BUILTIN_DIR / f"{t['id']}.yaml"
        if not t["stub"] and not f.exists():
            raise ValueError(
                f"{name}: {t['id']} has no scenario file (mark it stub: true or "
                f"add evalkit/scenarios/{t['id']}.yaml)"
            )
        t["scenario"] = None if t["stub"] else f.read_text(encoding="utf-8")
        t["doc"] = None if t["stub"] else yaml.safe_load(t["scenario"])
    users = [{"also_known_as": [], "stub": False, **t} for t in _user_types(user_dir)]
    ids = [t["id"] for t in defaults + users]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: an interaction type id is listed twice")
    for t in users:
        d = Path(user_dir or USER_DIR or default_user_dir())
        if (
            not re.fullmatch(rf"[a-z0-9_]{{1,{MAX_ID}}}", t["id"])
            or not (d / "scenarios" / f"{t['id']}.yaml").exists()
        ):
            raise ValueError(
                f"{d / 'interaction_types.yaml'}: user type {t['id']!r} needs an "
                f"id of letters, digits and _ and a file scenarios/{t['id']}.yaml"
            )
        custom_base = (
            t.get("evaluated_base") is True
            and isinstance(t.get("based_on"), str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", t["based_on"])
        )
        if t.get("based_on") not in {x["id"] for x in defaults} and not custom_base:
            raise ValueError(
                f"user type {t['id']} is based on {t.get('based_on')!r}, which is "
                "not a shipped type"
            )
        t["scenario"] = (d / "scenarios" / f"{t['id']}.yaml").read_text(encoding="utf-8")
        t["doc"] = yaml.safe_load(t["scenario"])
    clips = load_clip_defaults(clips_path)
    for cid, c in clips.items():
        if c["scenario"] not in ids:
            raise ValueError(
                f"clip {cid} uses scenario {c['scenario']}, which is not a type in {name}"
            )
    for t in defaults + users:
        t["clips"] = [
            {"clip": cid, "source": cfg["clip_source"]}
            for cid, c in sorted(clips.items())
            if c["scenario"] == t["id"]
        ]
    return {"types": defaults + users, "sources": [cfg["clip_source"]], "roles": [*ROLES, "torso"]}


def add_user_type(name, based_on, user_dir=None, *, evaluated_types=()) -> dict:
    """Copy the shipped scenario `based_on` to <user_dir>/scenarios/<id>.yaml and list the type in
    <user_dir>/interaction_types.yaml.
    Writes nothing unless every check passes; never overwrites a file. Returns the new entry {id,
    name, based_on}."""
    d = Path(user_dir or USER_DIR or default_user_dir())
    types = library_data(user_dir=d)["types"]  # also checks what is already there
    if not isinstance(name, str) or not name.strip():
        raise ValueError("enter a name")
    name = name.strip()
    tid = type_id(name)
    if not tid:
        raise ValueError("the name needs a letter or a digit")
    if len(name) > MAX_NAME or len(tid) > MAX_ID:
        raise ValueError(
            f"the name is too long (at most {MAX_NAME} characters, identifier at most {MAX_ID})"
        )
    if tid in {t["id"] for t in types}:
        raise ValueError(f"{tid} is already an interaction type")
    base = next(
        (t for t in types if t["id"] == based_on and t["scenario"] and not t["based_on"]), None
    )  # standalone shipped types; evaluated standalone custom scenarios are explicit inputs
    evaluated_base = False
    if base is None:
        base = next(
            (
                t
                for t in evaluated_types
                if t["id"] == based_on and t.get("scenario") and not t.get("based_on")
            ),
            None,
        )
        evaluated_base = base is not None
    if base is None:
        raise ValueError(
            f"cannot copy from {based_on!r}: pick a shipped type that has a scenario file"
        )
    text = copy_scenario(base["scenario"], tid, base["id"])
    scenario_from_dict(yaml.safe_load(text))
    entry = {"id": tid, "name": name, "based_on": base["id"]}
    if evaluated_base:
        entry["evaluated_base"] = True
    (d / "scenarios").mkdir(parents=True, exist_ok=True)
    sc = d / "scenarios" / f"{tid}.yaml"
    with open(sc, "x", encoding="utf-8") as fh:
        fh.write(text)
    try:
        (d / "interaction_types.yaml").write_text(
            user_file_text(_user_types(d) + [entry]), encoding="utf-8"
        )
    except OSError:
        sc.unlink()
        raise
    return entry
