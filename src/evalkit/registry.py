"""Metric registry (configs/metric_registry.yaml) and presets (configs/metric_sets.yaml): loading,
validation, selection."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from .resources import CONFIG_DIR

REGISTRY_PATH = CONFIG_DIR / "metric_registry.yaml"
SETS_PATH = CONFIG_DIR / "metric_sets.yaml"
DEFAULT_SELECTION = "quick"
ORIGINS = ("paper", "adapted", "custom")
STAGES = ("kinematic", "physics")
UNITS = ("per_agent", "pair")
SCOPES = ("whole_clip", "in_window")
SOURCES = ("reference", "physics_output")
STATUSES = ("implemented", "not_implemented")
REQUIRED = (
    "origin",
    "sources",
    "deviation",
    "verified_against_paper",
    "needs",
    "stage",
    "unit",
    "scope",
    "source_required",
    "result_keys",
    "status",
)


class RegistryError(ValueError):
    pass


def validate(rec: dict, key: str) -> dict:
    miss = [f for f in REQUIRED if f not in rec]
    if miss:
        raise RegistryError(f"registry record {key!r} lacks fields {miss}")
    for f, allowed in (
        ("origin", ORIGINS),
        ("stage", STAGES),
        ("unit", UNITS),
        ("scope", SCOPES),
        ("source_required", SOURCES),
        ("status", STATUSES),
    ):
        if rec[f] not in allowed:
            raise RegistryError(f"registry record {key!r}: {f} = {rec[f]!r} not in {allowed}")
    if not isinstance(rec["verified_against_paper"], bool):
        raise RegistryError(
            f"registry record {key!r}: verified_against_paper must be true or false"
        )
    if rec["origin"] == "custom" and rec["sources"]:
        raise RegistryError(f"registry record {key!r} is custom and must not claim a paper")
    if rec["origin"] != "custom" and not rec["sources"]:
        raise RegistryError(
            f"registry record {key!r} is {rec['origin']} and needs at least one source"
        )
    for s in rec["sources"]:
        if not (isinstance(s, dict) and s.get("paper") and s.get("ref")):
            raise RegistryError(f"registry record {key!r}: every source needs paper and ref")
    if rec.get("alias_of") is not None and not (
        isinstance(rec["alias_of"], dict) and rec["alias_of"]
    ):
        raise RegistryError(f"registry record {key!r}: alias_of must map scenario -> metric key")
    return {"verified_note": "", "inspiration": "", "definition": "", "alias_of": None, **rec}


@cache
def _load(path: str) -> dict:
    raw = (yaml.safe_load(Path(path).read_text()) or {}).get("metrics") or {}
    return {k: {"key": k, **validate(v, k)} for k, v in raw.items()}


def load_registry(path=None) -> dict:
    """{key: record} in file order."""
    return _load(str(path or REGISTRY_PATH))


@cache
def _load_sets(path: str) -> dict:
    return (yaml.safe_load(Path(path).read_text()) or {}).get("presets") or {}


def load_presets(path=None) -> dict:
    return _load_sets(str(path or SETS_PATH))


def resolve(spec=None, registry=None, presets=None) -> list:
    """'quick', 'feet,awd', ['interaction', 'jerk'] -> ordered unique registry keys. Unknown names
    raise RegistryError."""
    reg = registry if registry is not None else load_registry()
    pre = presets if presets is not None else load_presets()
    items = [spec or DEFAULT_SELECTION] if isinstance(spec, (str, type(None))) else list(spec)
    names = [n.strip() for it in items for n in str(it).split(",") if n.strip()]
    out = []
    for n in names:
        if n in pre:
            keys = list(reg) if pre[n] == "*" else list(pre[n])
            bad = [k for k in keys if k not in reg]
            if bad:
                raise RegistryError(f"preset {n!r} lists unknown metric keys {bad}")
        elif n in reg:
            keys = [n]
        else:
            raise RegistryError(
                f"unknown metric or preset {n!r}; metrics: {sorted(reg)}; presets: {sorted(pre)}"
            )
        out += [k for k in keys if k not in out]
    return out


def effective_key(key: str, scenario: str, registry=None):
    """The metric key to run for a clip's scenario: the key itself, or an alias's target (None =
    the alias does not apply)."""
    reg = registry or load_registry()
    a = reg[key]["alias_of"]
    return key if not a else a.get(scenario)


def expand_keys(keys, scenarios, registry=None) -> list:
    """Selected keys with aliases replaced by their targets for the given scenarios (for footers
    and plot panels)."""
    reg = registry or load_registry()
    out = []
    for k in keys:
        for e in (
            [k]
            if not reg[k]["alias_of"]
            else [reg[k]["alias_of"][sc] for sc in scenarios if sc in reg[k]["alias_of"]] or [k]
        ):
            if e not in out:
                out.append(e)
    return out


def record_for_result_key(result_key: str, registry=None):
    """The first record that lists `result_key` ('<scope>.<key>' or a top-level section); None if
    none does."""
    for rec in (registry or load_registry()).values():
        if result_key in rec["result_keys"]:
            return rec
    return None


def source_text(rec: dict) -> str:
    return "; ".join(f"{s['paper']} {s['ref']}" for s in rec["sources"]) or "none (custom)"


def flags(rec: dict) -> str:
    return " ".join(
        f
        for f in (
            "CUSTOM" if rec["origin"] == "custom" else "",
            "UNVERIFIED" if not rec["verified_against_paper"] else "",
        )
        if f
    )


def list_text(keys=None) -> str:
    from .report import _table

    reg = load_registry()
    rows = [
        [
            k,
            reg[k]["stage"],
            reg[k]["unit"],
            reg[k]["scope"],
            reg[k]["origin"],
            source_text(reg[k]),
            ", ".join(reg[k]["needs"]),
            "verified" if reg[k]["verified_against_paper"] else "unverified",
        ]
        + (
            ["alias: " + ", ".join(f"{sc} -> {t}" for sc, t in reg[k]["alias_of"].items())]
            if reg[k]["alias_of"]
            else []
            if reg[k]["status"] == "implemented"
            else ["not implemented"]
        )
        for k in (keys or reg)
    ]
    rows = [r + [""] * (9 - len(r)) for r in rows]
    return _table(
        "METRICS (registry: configs/metric_registry.yaml)",
        ["key", "stage", "unit", "scope", "origin", "sources", "needs", "verified", "status"],
        rows,
    )


def cite_text(keys) -> str:
    reg = load_registry()
    out = []
    for k in keys:
        r = reg[k]
        out.append(
            f"{k}  [{r['origin']}{', ' + flags(r) if flags(r) else ''}]\n  source: {source_text(r)}"
            + (
                "  (REPORTED from docs/metrics.pdf, not checked against the paper)"
                if r["sources"]
                else ""
            )
            + "\n  deviation: "
            + (
                r["deviation"]
                or ("none" if r["origin"] != "custom" else "n/a (custom metric, no paper)")
            )
            + (
                f"\n  inspiration: {r['inspiration']}"
                if r["origin"] == "custom" and r["inspiration"] not in ("", "none named")
                else ""
            )
            + "\n  verified against paper: "
            + (
                "yes" + (" (" + r["verified_note"] + ")" if r["verified_note"] else "")
                if r["verified_against_paper"]
                else "no"
            )
            + ("" if r["status"] == "implemented" else "\n  status: NOT IMPLEMENTED")
        )
    return "\n\n".join(out)


def references_markdown() -> str:
    """The README 'Metric references' table, generated from the registry."""

    def cell(s):
        return str(s).replace("|", "/").replace("\n", " ")

    out = [
        "| key | origin | sources (REPORTED from docs/metrics.pdf) | "
        "deviation | verified | needs | stage | unit | scope | source "
        "required | status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in load_registry().items():
        out.append(
            "| "
            + " | ".join(
                cell(c)
                for c in (
                    f"`{k}`",
                    r["origin"],
                    source_text(r),
                    r["deviation"] or "-",
                    "yes" if r["verified_against_paper"] else "no",
                    ", ".join(r["needs"]),
                    r["stage"],
                    r["unit"],
                    r["scope"],
                    r["source_required"],
                    ("alias: " + ", ".join(f"{sc} -> {t}" for sc, t in r["alias_of"].items()))
                    if r["alias_of"]
                    else "implemented"
                    if r["status"] == "implemented"
                    else "not implemented",
                )
            )
            + " |"
        )
    return "\n".join(out)
