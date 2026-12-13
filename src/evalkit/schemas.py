"""Evaluator document versions, compatible with the upstream plugin's four families.

Untagged objects remain legacy inputs. Version checks are separate from each reader's
shape/content validation. Writers are migrated individually; defining a family here does
not mean every producer and consumer has adopted it yet.
"""

from __future__ import annotations

FAMILIES = {
    "report": ("interaction-eval.report", 1),
    "physics_ib": ("interaction-eval.physics-ib", 1),
    "gap_curves": ("interaction-eval.gap-curves", 1),
    "page_data": ("interaction-eval.page-data", 1),
}
REPORT_SCHEMA, REPORT_VERSION = FAMILIES["report"]
REPORT_SCHEMA_ID = f"{REPORT_SCHEMA}.v{REPORT_VERSION}"
RULES_VERSION = 1


def schema_id(family: str) -> str:
    name, version = FAMILIES[family]
    return f"{name}.v{version}"


def stamp(family: str) -> dict:
    return {"schema": schema_id(family), "schema_version": FAMILIES[family][1]}


def check(document: dict, family: str, where: str) -> None:
    if not isinstance(document, dict):
        raise ValueError(f"{where}: a {family} document must be an object")
    if "schema" not in document and "schema_version" not in document:
        return
    name, supported = FAMILIES[family]
    identifier, version = document.get("schema"), document.get("schema_version")
    if type(version) is not int or version < 1:
        raise ValueError(f"{where}: schema_version must be a positive integer")
    if identifier != f"{name}.v{version}":
        raise ValueError(
            f"{where}: schema and schema_version do not identify {family} version {version}"
        )
    if version > supported:
        raise ValueError(
            f"{where}: {family} version {version} is newer than supported version {supported}"
        )


def report_stamp() -> dict:
    return stamp("report")


def check_report_record(record: dict, where: str = "report.json") -> None:
    check(record, "report", where)
    result = record.get("result", {})
    if not isinstance(result, dict):
        raise ValueError(f"{where}: result must be an object")
    blocks = result.get("physics_ib", {})
    if not isinstance(blocks, dict):
        raise ValueError(f"{where}: physics_ib must be an object")
    for controller, block in blocks.items():
        check(block, "physics_ib", f"{where}: physics_ib {controller}")
