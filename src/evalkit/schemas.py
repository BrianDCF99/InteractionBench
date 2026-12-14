"""Evaluator document versions, compatible with the upstream plugin's four families.

Four documents carry their own `schema` and `schema_version` keys, first in the document:

- report: every record of report.json (the file is a bare list, so each record is stamped);
- physics_ib: each physics block of a record (`result.physics_ib.<controller>`);
- gap_curves: gap_curves.json;
- page_data: the data of the metrics page (`evalkit.page_data`).

Every writer stamps the current version. Every reader checks it: a document without either key
was written before versions existed and is read as it always was; a document of another schema,
a malformed stamp or a newer version is refused with `SchemaError`, naming the versions. A
version changes only when a key is renamed or removed; adding keys keeps it. Version checks are
separate from each reader's shape and content validation.

evalkit/web/schema_core.js is the same check for the page; tests keep the two equal.
"""

from __future__ import annotations

from typing import Any

FAMILIES = {
    "report": ("interaction-eval.report", 1),
    "physics_ib": ("interaction-eval.physics-ib", 1),
    "gap_curves": ("interaction-eval.gap-curves", 1),
    "page_data": ("interaction-eval.page-data", 1),
}
REPORT_SCHEMA, REPORT_VERSION = FAMILIES["report"]
REPORT_SCHEMA_ID = f"{REPORT_SCHEMA}.v{REPORT_VERSION}"
RULES_VERSION = 1


class SchemaError(ValueError):
    """A document of another schema, with a malformed stamp, or newer than this evaluator reads."""


def schema_id(family: str) -> str:
    name, version = FAMILIES[family]
    return f"{name}.v{version}"


def stamp(family: str) -> dict:
    """The two keys a document of this family starts with."""
    return {"schema": schema_id(family), "schema_version": FAMILIES[family][1]}


def _shown(identifier) -> str:
    """A found schema id as a message shows it: short printable text quoted, anything else not."""
    if (
        isinstance(identifier, str)
        and len(identifier) <= 100
        and all(" " <= c <= "~" for c in identifier)
    ):
        return f'"{identifier}"'
    return "(not readable text)"


def check(document: Any, family: str, where: str) -> None:
    """Raise when `document` is not an object (ValueError) or is not a version of `family` this
    evaluator reads (SchemaError). A document with neither key is a legacy document and passes."""
    if not isinstance(document, dict):
        raise ValueError(f"{where}: {family} data must be an object")
    if "schema" not in document and "schema_version" not in document:
        return
    name, supported = FAMILIES[family]
    identifier, version = document.get("schema"), document.get("schema_version")
    if "schema" not in document:
        raise SchemaError(f"{where}: {family} data has schema_version but no schema")
    if not isinstance(identifier, str) or not identifier.startswith(name + ".v"):
        raise SchemaError(f"{where}: {family} data has schema {_shown(identifier)}, not {name}.vN")
    if type(version) is not int or version < 1:
        raise SchemaError(
            f"{where}: {family} data has a schema_version that is not a positive whole number"
        )
    if identifier != f"{name}.v{version}":
        raise SchemaError(
            f"{where}: {family} data has schema {_shown(identifier)} but schema_version {version}"
        )
    if version > supported:
        raise SchemaError(
            f"{where}: {family} data is schema version {version}; this evaluator reads up to "
            f"version {supported}"
        )


def report_stamp() -> dict:
    return stamp("report")


def check_report_record(record: Any, where: str = "report.json") -> None:
    """A report.json record and the physics blocks inside it."""
    check(record, "report", where)
    result = record.get("result", {})
    if not isinstance(result, dict):
        raise ValueError(f"{where}: result must be an object")
    blocks = result.get("physics_ib", {})
    if not isinstance(blocks, dict):
        raise ValueError(f"{where}: physics_ib must be an object")
    for controller, block in blocks.items():
        check(block, "physics_ib", f"{where}: physics_ib {controller}")


def check_records(records: Any, where: str = "report.json") -> list:
    """The records of one report.json, each checked; returns them unchanged."""
    if not isinstance(records, list):
        raise ValueError(f"{where}: a report must be a list of run records")
    for record in records:
        check_report_record(record, where)
    return records
