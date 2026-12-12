"""The basis and the origin of every threshold a result used.

basis  (what the value rests on): guess | reported | observed | calibrated, plus a source text.
For a scenario's thresholds it is read from the scenario
       file (`basis:`); for the others from configs/thresholds.yaml. A value with no stated basis
       is a `guess` whose source says so; it is never
       silently promoted.
origin (where the value used came from): "default" = read from a shipped file, with its name and
sha256; "user" = anything else (a CLI flag, a
       clips.yaml override, a scenario file the user wrote or edited, the Rules page), with a
       `from` text.
Both are written into report.json (meta.thresholds) beside the value. Nothing here changes a
threshold or a metric value.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from pathlib import Path

import yaml

from .resources import CONFIG_DIR

BASES = ("guess", "reported", "observed", "calibrated")

GLOBALS_PATH = CONFIG_DIR / "thresholds.yaml"
NOT_STATED = "not stated in the scenario file: a value without a source"
_cache = {}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_basis(key: str, info) -> dict:
    """{basis, source} of one threshold as written in a file; ValueError for a basis outside the
    vocabulary."""
    if not isinstance(info, dict) or info.get("basis") not in BASES:
        raise ValueError(
            f"basis of {key!r} must be {{basis: one of {', '.join(BASES)}; source: text}}, got {info!r}"  # noqa: E501 (retained literal/expectation)
        )
    src = str(info.get("source") or "").strip()
    if not src:
        raise ValueError(f"basis of {key!r} needs a source text")
    return {"basis": info["basis"], "source": src}


def default_basis(source: str = NOT_STATED) -> dict:
    return {"basis": "guess", "source": source}


def load_global_basis(path=None) -> dict:
    """key -> {name, unit, basis, source, defined_in, changeable} from configs/thresholds.yaml."""
    p = Path(path or GLOBALS_PATH)
    key = str(p.resolve())
    if key not in _cache:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _cache[key] = {
            k: {
                **check_basis(k, v),
                "value": v.get("value"),
                "name": v.get("name", k),
                "unit": v.get("unit", ""),
                "defined_in": v.get("defined_in", ""),
                "changeable": v.get("changeable", ""),
            }
            for k, v in (doc.get("thresholds") or {}).items()
        }
    return _cache[key]


def default_value(key: str):
    """The shipped default of a threshold: the `value` in configs/thresholds.yaml (the one place
    the code reads its defaults from). A list comes back as a list."""
    v = load_global_basis()[key]["value"]
    return list(v) if isinstance(v, (list, tuple)) else v


def origin_default(file: str, sha256: str, defined_in: str = None) -> dict:
    o = {
        "kind": "default",
        "from": "shipped default",
        "file": file,
        "sha256": sha256,
        "equals_shipped_default": True,
    }
    if defined_in:
        o["defined_in"] = defined_in
    return o


def origin_user(
    source: str, file: str = None, sha256: str = None, equals_shipped_default=None
) -> dict:
    return {
        "kind": "user",
        "from": source,
        "file": file,
        "sha256": sha256,
        "equals_shipped_default": equals_shipped_default,
    }


def entry(
    value, unit: str, basis: dict, origin: dict, name: str = None, changeable: str = None
) -> dict:
    out = {
        "value": value,
        "unit": unit,
        "basis": basis["basis"],
        "basis_source": basis["source"],
        "origin": origin,
    }
    if name:
        out["name"] = name
    if changeable:
        out["changeable"] = changeable
    return out


def global_entry(
    key: str, value, user_from: str = None, default_value=None, check_default: bool = False
) -> dict:
    """The record of one non-scenario threshold. user_from: where a non-default value came from (a
    CLI flag, 'caller argument'); with check_default,
    a value that differs from default_value is a user value even when nobody said where it came
    from."""
    info = load_global_basis()[key]
    if (
        user_from is None
        and check_default
        and default_value is not None
        and _differs(value, default_value)
    ):
        user_from = "caller argument (differs from the shipped default)"
    if user_from is not None:
        origin = origin_user(
            user_from,
            equals_shipped_default=(not _differs(value, default_value))
            if default_value is not None
            else None,
        )
    else:
        origin = origin_default(
            GLOBALS_PATH.relative_to(GLOBALS_PATH.parents[1]).as_posix(),
            sha256_file(GLOBALS_PATH),
            info["defined_in"],
        )
    return entry(value, info["unit"], info, origin, info["name"], info["changeable"])


def _differs(a, b) -> bool:
    try:
        return list(a) != list(b)
    except TypeError:
        return a != b


def threshold_phrase(value, unit: str, origin: dict) -> str:
    """'at default threshold 0.3 m' for a shipped value, 'at user threshold 0.25 m' for a value
    the user set; the label a yes/no carries."""
    kind = "user" if (origin or {}).get("kind") == "user" else "default"
    return f"at {kind} threshold {format_value(value)}{(' ' + unit) if unit else ''}"


def summarize(entries: dict) -> dict:
    """{guess: n, reported: n, observed: n, calibrated: n, total: n, user: n} over a dict of
    threshold records."""
    out = {b: 0 for b in BASES}
    for e in entries.values():
        out[e["basis"]] += 1
    out["total"] = sum(out[b] for b in BASES)
    out["user"] = sum(1 for e in entries.values() if (e.get("origin") or {}).get("kind") == "user")
    return out


def summary_text(counts: dict) -> str:
    return ", ".join(f"{b}: {counts[b]}" for b in BASES)


# which thresholds each registry metric depends on (the long CSV names them beside the value).
# "success.*" and "window" expand to the keys a result holds.
WINDOW_KEYS = ("trigger.tau_m", "trigger.k_frames", "trigger.margin_m")
METRIC_THRESHOLDS = {
    "foot_skating_duration": ("skating.theta_m_s", "skating.near_ground_m"),
    "foot_skating_max_velocity": ("skating.near_ground_m",),
    "foot_penetration_duration": ("floor.height_m",),
    "foot_penetration_max_depth": ("floor.height_m",),
    "penetration_duration_tol_1cm": ("floor.height_m",),
    "true_sole_foot_height": ("floor.height_m",),
    "sphere_inter_robot_penetration": ("contact.tolerance_cm",),
    "contact_prf1": ("f1.taus_m",),
    "contact_prf1_in_window": ("f1.taus_m", "window"),
    "task_success": ("success.*", "window"),
    "wrist_in_torso_share": ("torso_box.depth_m", "window"),
    "wrist_to_torso_box_distance": ("torso_box.depth_m", "window"),
    "hand_gap": ("window",),
    "hand_gap_wrist_min4_hug": ("window",),
    "hand_gap_wrist_rr_handshake": ("window",),
    "hand_gap_handbody_min4_hug": ("window",),
    "hand_gap_handbody_rr_handshake": ("window",),
}
NOT_RECORDED = "not recorded"


def format_value(v) -> str:
    """A threshold value as text, the same way web/metrics_prototype/js/00_core.js writes it: 30.0
    -> '30', 0.35 -> '0.35', a list as '[0.2, 0.35]'."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(format_value(x) for x in v) + "]"
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def keys_for_metric(metric_key: str, thresholds: dict) -> list:
    out = []
    for k in METRIC_THRESHOLDS.get(metric_key, ()):
        out += (
            list(WINDOW_KEYS)
            if k == "window"
            else [x for x in thresholds if x.startswith("success.")]
            if k == "success.*"
            else [k]
        )
    return [k for k in out if k in thresholds]


def describe_for_metric(metric_key: str, thresholds) -> tuple:
    """(threshold text, basis text, origin text) for one metric, aligned item by item (';
    '-separated), for the CSV exports. A metric with no
    threshold gives ('', '', ''); a metric that has some but whose report recorded none gives 'not
    recorded' in all three."""
    if metric_key not in METRIC_THRESHOLDS:
        return "", "", ""
    if not thresholds:
        return NOT_RECORDED, NOT_RECORDED, NOT_RECORDED
    ks = keys_for_metric(metric_key, thresholds)
    return (
        "; ".join(
            f"{k}={format_value(thresholds[k]['value'])}{(' ' + thresholds[k]['unit']) if thresholds[k]['unit'] else ''}"  # noqa: E501 (retained literal/expectation)
            for k in ks
        ),
        "; ".join(thresholds[k]["basis"] for k in ks),
        "; ".join(thresholds[k]["origin"]["kind"] for k in ks),
    )


# ============================================================================================
# settings: defaults, a user config file, CLI flags
SETTABLE = frozenset(
    {
        "skating.theta_m_s",
        "skating.near_ground_m",
        "floor.height_m",
        "contact.tolerance_cm",
        "f1.taus_m",
        "large_angle.threshold_rad",
        "fall.rule_a.pelvis_z_m",
        "fall.rule_a.min_duration_s",
        "fall.rule_a.torso_force_n",
        "fall.rule_c.height_error_m",
        "fall.rule_c.rotation_error_rad",
        "fall.custom.pelvis_z_m",
        "fall.custom.min_duration_s",
        "fall.custom.torso_force_n",
    }
)
FALL_RULES = ("A", "C", "custom")
CONFIG_KEYS = ("thresholds_version", "fall_rule", "values")


@dataclasses.dataclass(frozen=True)
class FallRule:
    """The fall rule in force: which one (A = InteractionBench's, C = the PDF's, custom = the
    reader's) and its numbers. `torso_force_n` is the custom rule's
    optional floor-contact force (a pelvis or torso contact above it also counts as a fall); rule
    B's force (`rule_b_force_n`) is only reported beside."""

    rule: str
    pelvis_z_m: float
    min_duration_s: float
    torso_force_n: float = None
    height_error_m: float = 0.25
    rotation_error_rad: float = 0.8
    rule_b_force_n: float = 0.01
    is_default: bool = True


def _num(key, v, positive=True):
    if (
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or v != v
        or v in (float("inf"), float("-inf"))
    ):
        raise ValueError(f"{key}: must be a number, got {v!r}")
    if (v <= 0) if positive else (v < 0):
        raise ValueError(f"{key}: must be {'above' if positive else 'at least'} 0, got {v!r}")
    return float(v)


def check_value(key: str, v):
    """A user's value for a threshold, validated and normalised (ValueError names the key)."""
    if key == "f1.taus_m":
        if not isinstance(v, (list, tuple)) or not v:
            raise ValueError(f"{key}: must be a non-empty list of distances in m, got {v!r}")
        return [_num(key, x) for x in v]
    if key == "fall.custom.torso_force_n":
        return None if v is None else _num(key, v, positive=False)
    if key == "floor.height_m":
        _num(
            key,
            abs(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v,
            positive=False,
        )
        return float(v)
    if key in ("skating.theta_m_s", "contact.tolerance_cm"):
        return _num(key, v, positive=False)
    return _num(key, v)


class ThresholdSettings:
    """The thresholds in force for a run: the shipped defaults (configs/thresholds.yaml),
    overridden by a user's thresholds config file, overridden by CLI flags.
    Each value keeps its origin (default with file and hash, or user with where it came from) and,
    for a user value, the basis the user gave (else a stated guess).

    Config file (YAML or JSON):
        thresholds_version: 1
        fall_rule: custom                       # A (default) | C | custom
        values:
          fall.custom.pelvis_z_m: 0.5           # a number, or {value: 0.5, basis: guess, source:
          "my note"}
          fall.custom.min_duration_s: 0.3
          fall.custom.torso_force_n: 5          # optional; leave out or null to ignore floor
          contact
          skating.near_ground_m: 0.06
          f1.taus_m: [0.25, 0.5]
    """

    def __init__(self):
        self.values, self.origins, self.bases = {}, {}, {}
        self.fall_rule_name, self.fall_rule_origin, self.fall_rule_basis = "A", None, None
        self.file = None

    def snapshot(self) -> dict:
        """Keep effective values and provenance so a later Apply uses the original definitions."""
        return copy.deepcopy(
            {
                "schema": "evalkit.threshold-settings.v1",
                "entries": {key: self.entry(key) for key in sorted(SETTABLE)},
                "fall_rule": self.fall_rule_name,
                "fall_rule_origin": self.fall_rule_origin,
                "fall_rule_basis": self.fall_rule_basis,
                "file": self.file,
            }
        )

    @classmethod
    def from_snapshot(cls, document):
        if (
            not isinstance(document, dict)
            or document.get("schema") != "evalkit.threshold-settings.v1"
        ):
            raise ValueError("invalid saved threshold settings")
        entries = document.get("entries")
        # Older v1 snapshots predate the configurable large-angle threshold. It was
        # fixed at the shipped default; keep those saved evaluations readable.
        if not isinstance(entries, dict) or set(entries) not in (
            SETTABLE,
            SETTABLE - {"large_angle.threshold_rad"},
        ):
            raise ValueError("saved threshold settings have incomplete or unknown entries")
        result = cls()
        for key, item in entries.items():
            if not isinstance(item, dict):
                raise ValueError(f"invalid saved threshold entry {key}")
            value = item.get("value")
            if value is not None or default_value(key) is not None:
                result.values[key] = check_value(key, value)
            origin = item.get("origin")
            if not isinstance(origin, dict) or origin.get("kind") not in ("default", "user"):
                raise ValueError(f"invalid saved threshold origin {key}")
            result.origins[key] = copy.deepcopy(origin)
            result.bases[key] = check_basis(
                key, {"basis": item.get("basis"), "source": item.get("basis_source")}
            )
        result.fall_rule_name = document.get("fall_rule")
        if result.fall_rule_name not in FALL_RULES:
            raise ValueError("invalid saved fall rule")
        for name in ("fall_rule_origin", "fall_rule_basis", "file"):
            value = document.get(name)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"invalid saved threshold {name}")
            setattr(result, name, copy.deepcopy(value))
        result.fall_rule()
        return result

    # ---- loading
    @classmethod
    def load(cls, path=None, cli: dict = None, cli_fall_rule: str = None):
        """cli: {threshold key: (value, 'CLI flag --x')}; cli_fall_rule: the --fall-rule value
        (None when not given)."""
        self = cls()
        if path is not None:
            p = Path(path)
            if not p.is_file():
                raise ValueError(f"thresholds config not found: {p}")
            doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            self = self.with_document(doc, name=p.name, sha=sha256_file(p), validate=False)
        for key, (v, how) in (cli or {}).items():
            v = check_value(key, v)
            self.values[key] = v
            self.origins[key] = origin_user(how, equals_shipped_default=(v == default_value(key)))
            self.bases[key] = default_basis(
                f"set by the user with {how.replace('CLI flag ', '')}; no source given"
            )
        if cli_fall_rule is not None:
            if cli_fall_rule not in FALL_RULES:
                raise ValueError(f"--fall-rule must be one of {FALL_RULES}, got {cli_fall_rule!r}")
            self.fall_rule_name, self.fall_rule_origin = (
                cli_fall_rule,
                origin_user("CLI flag --fall-rule", equals_shipped_default=cli_fall_rule == "A"),
            )
        if self.fall_rule_name != "A":
            self.fall_rule_basis = (
                default_basis("chosen by the user; no source given")
                if self.fall_rule_name == "custom"
                else {
                    "basis": "reported",
                    "source": "the PDF's fall rule (docs/metrics.pdf 3.4), chosen by the user",
                }
            )
        self.fall_rule()  # validates (a custom rule needs its height and time)
        return self

    def with_document(self, doc, *, name="Rules page", sha=None, validate=True):
        """Override only explicitly supplied settings, preserving every other run's provenance."""
        self = copy.deepcopy(self)
        if not isinstance(doc, dict) or set(doc) - set(CONFIG_KEYS):
            raise ValueError(
                f"{name}: top-level keys must be among {CONFIG_KEYS}; got {sorted(doc) if isinstance(doc, dict) else doc!r}"  # noqa: E501 (retained literal/expectation)
            )
        if doc.get("thresholds_version", 1) != 1:
            raise ValueError(f"{name}: thresholds_version must be 1")
        here = f"thresholds config file {name}"
        self.file = {"name": name, "sha256": sha}
        if "fall_rule" in doc:
            if doc["fall_rule"] not in FALL_RULES:
                raise ValueError(
                    f"{name}: fall_rule must be one of {FALL_RULES}, got {doc['fall_rule']!r}"
                )
            self.fall_rule_name, self.fall_rule_origin = (
                doc["fall_rule"],
                origin_user(here, name, sha, doc["fall_rule"] == "A"),
            )
        if doc.get("values") is not None and not isinstance(doc["values"], dict):
            raise ValueError(f"{name}: values must be an object")
        for key, raw in (doc.get("values") or {}).items():
            if key not in SETTABLE:
                raise ValueError(
                    f"{name}: {key!r} is not a threshold you can set; allowed: {sorted(SETTABLE)}"
                )
            body = raw if isinstance(raw, dict) else {"value": raw}
            if set(body) - {"value", "basis", "source"}:
                raise ValueError(f"{name}: {key}: allowed fields are value, basis, source")
            v = check_value(key, body.get("value"))
            self.values[key] = v
            self.origins[key] = origin_user(here, name, sha, v == default_value(key))
            self.bases[key] = (
                check_basis(key, body)
                if "basis" in body or "source" in body
                else default_basis(f"set by the user in {name}; no source given")
            )
        if "fall_rule" in doc:
            if self.fall_rule_name != "custom":
                for key in tuple(self.values):
                    if key.startswith("fall.custom."):
                        self.values.pop(key, None)
                        self.origins.pop(key, None)
                        self.bases.pop(key, None)
            self.fall_rule_basis = (
                default_basis("chosen by the user; no source given")
                if self.fall_rule_name != "C"
                else {
                    "basis": "reported",
                    "source": "the PDF's fall rule (docs/metrics.pdf 3.4), chosen by the user",
                }
            )
        if validate:
            self.fall_rule()
        return self

    # ---- reading
    def value(self, key: str):
        return self.values[key] if key in self.values else default_value(key)

    def origin(self, key: str) -> dict:
        return self.origins.get(key) or origin_default(
            GLOBALS_PATH.relative_to(GLOBALS_PATH.parents[1]).as_posix(),
            sha256_file(GLOBALS_PATH),
            load_global_basis()[key]["defined_in"],
        )

    def basis(self, key: str) -> dict:
        return self.bases.get(key) or {k: load_global_basis()[key][k] for k in ("basis", "source")}

    def entry(self, key: str, value=None, user_from=None) -> dict:
        """The record of one threshold for report.json: `value` is what was actually used
        (default: this settings' value); `user_from` says where a value a caller
        passed outside the settings came from ('CLI flag --theta'); a value that differs from the
        shipped default with no stated origin is a user value."""
        info = load_global_basis()[key]
        v = self.value(key) if value is None else value
        if key in self.origins:
            origin, basis = self.origins[key], self.basis(key)
        elif user_from is not None:
            origin, basis = (
                origin_user(
                    user_from if isinstance(user_from, str) else user_from.get("from", "user"),
                    equals_shipped_default=not _differs(v, info["value"]),
                ),
                self.basis(key),
            )
        elif info["value"] is not None and _differs(v, info["value"]):
            origin, basis = (
                origin_user(
                    "caller argument (differs from the shipped default)",
                    equals_shipped_default=False,
                ),
                self.basis(key),
            )
        else:
            origin, basis = self.origin(key), self.basis(key)
        return entry(v, info["unit"], basis, origin, info["name"], info["changeable"])

    def fall_rule(self) -> FallRule:
        name = self.fall_rule_name
        custom = [
            self.values.get(k) for k in ("fall.custom.pelvis_z_m", "fall.custom.min_duration_s")
        ]
        if name == "custom" and None in custom:
            raise ValueError(
                "fall_rule custom needs fall.custom.pelvis_z_m and fall.custom.min_duration_s (and optionally fall.custom.torso_force_n)"  # noqa: E501 (retained literal/expectation)
            )
        if name != "custom" and any(k.startswith("fall.custom.") for k in self.values):
            raise ValueError(
                "fall.custom.* values are set but the fall rule is not custom: choose --fall-rule custom (or fall_rule: custom)"  # noqa: E501 (retained literal/expectation)
            )
        a = (self.value("fall.rule_a.pelvis_z_m"), self.value("fall.rule_a.min_duration_s"))
        z, s_ = custom if name == "custom" else a
        return FallRule(
            rule=name,
            pelvis_z_m=z,
            min_duration_s=s_,
            torso_force_n=self.values.get("fall.custom.torso_force_n")
            if name == "custom"
            else None,
            height_error_m=self.value("fall.rule_c.height_error_m"),
            rotation_error_rad=self.value("fall.rule_c.rotation_error_rad"),
            rule_b_force_n=self.value("fall.rule_a.torso_force_n"),
            is_default=name == "A"
            and (self.fall_rule_origin or {}).get("kind") != "user"
            and not any(
                k.startswith("fall.") and self.origin(k).get("kind") == "user" for k in self.values
            ),
        )

    def fall_thresholds(self) -> dict:
        """The records of the fall thresholds for a physics block: the selection, rule A and C
        numbers, rule B's force, the large-angle line, and (for a custom
        rule) the reader's own numbers."""
        out = {"fall.rule": self._rule_entry()}
        keys = [
            "fall.rule_a.pelvis_z_m",
            "fall.rule_a.min_duration_s",
            "fall.rule_a.torso_force_n",
            "fall.rule_c.height_error_m",
            "fall.rule_c.rotation_error_rad",
        ]
        if self.fall_rule_name == "custom":
            keys += ["fall.custom.pelvis_z_m", "fall.custom.min_duration_s"] + (
                ["fall.custom.torso_force_n"]
                if self.values.get("fall.custom.torso_force_n") is not None
                else []
            )
        for k in keys:
            out[k] = self.entry(k)
        out["large_angle.threshold_rad"] = self.entry("large_angle.threshold_rad")
        return out

    def _rule_entry(self) -> dict:
        info = load_global_basis()["fall.rule"]
        origin = self.fall_rule_origin or origin_default(
            GLOBALS_PATH.relative_to(GLOBALS_PATH.parents[1]).as_posix(),
            sha256_file(GLOBALS_PATH),
            info["defined_in"],
        )
        return entry(
            self.fall_rule_name,
            "",
            self.fall_rule_basis or {"basis": info["basis"], "source": info["source"]},
            origin,
            info["name"],
            info["changeable"],
        )


# The reader's pass/fail line on these metrics is shown beside the tool's own verdict: the
# built-in success rule of the scenario (handshake: hands closer than 0.3 m for
# 10 frames; hug: a wrist within 0.45 m of the partner's torso for 3 frames). "same" = the line
# and the rule measure the same quantity; "other" = they do not (the hug
# rule is to the partner's torso, the hug hand-gap line is hand to hand). Every other metric has
# no default threshold. The default is shown for comparison only.
DEFAULT_VERDICT_FOR = {
    "hand_gap_wrist_rr_handshake": "same",
    "wrist_to_torso_box_distance": "same",
    "hand_gap_wrist_min4_hug": "other",
}
