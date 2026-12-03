"""Import receipts and the lineage they give to references prepared from imported motion.

``interactionbench import-motion`` writes ``import-receipt.json`` beside its outputs.
The joint-motion schema read by the retargeters has no room for provenance, so the
receipt is the record of the raw input. When a setup's ``source`` lies next to a
receipt, preparation calls :func:`import_lineage` and embeds the result in the
retargeted reference's provenance, so raw-input identity survives retargeting.
"""

import hashlib
from pathlib import Path
from typing import Any

from ..api import InteractionBenchError
from ..files import parse_json

RECEIPT_SCHEMA = "interactionbench.motion-import.v1"
RECEIPT_NAME = "import-receipt.json"
JOINT_MOTION_NAME = "joint-motion.json"
SOURCE_MODEL_NAME = "source-model.xml"
EXTRACTED_NAME = "extracted.npz"
BLENDER_LOG_NAME = "blender.log"
INPUTS_DIRECTORY = "inputs"
_RESTORE = (
    "restore the receipt written by `interactionbench import-motion` or import the motion again"
)


def _receipt_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise InteractionBenchError(f"Cannot read import receipt {path}: {error}") from error


def parse_receipt(data: bytes, path: Path) -> dict[str, Any]:
    """Decode and check receipt bytes that were already read from `path`.

    Parsing the captured bytes, rather than reading the file again, keeps a receipt's
    contents and any hash computed from the same bytes consistent with each other.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise InteractionBenchError(
            f"{path} is not UTF-8 text (invalid byte at offset {error.start}); {_RESTORE}"
        ) from error
    try:
        document = parse_json(text, f"Import receipt {path}")
    except InteractionBenchError as error:
        raise InteractionBenchError(f"{error}; {_RESTORE}") from error
    if not isinstance(document, dict) or document.get("schema") != RECEIPT_SCHEMA:
        raise InteractionBenchError(f"{path} is not an {RECEIPT_SCHEMA} receipt")
    if document.get("status") != "complete":
        raise InteractionBenchError(f"{path} does not describe a completed import")
    outputs = document.get("outputs")
    if not isinstance(outputs, dict) or not all(
        isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
        for entry in outputs.values()
    ):
        raise InteractionBenchError(f"{path} lacks output hashes")
    return document


def read_receipt(path: Path) -> dict[str, Any]:
    """Load an import receipt and check the fields other tools rely on."""
    return parse_receipt(_receipt_bytes(path), path)


def import_lineage(source: Path, source_sha256: str) -> dict[str, Any] | None:
    """Raw-input lineage for a retargeter source, or None when no receipt is beside it.

    A receipt describes the source only when it lists a file of the same name with the
    same hash. Otherwise the source was edited or replaced after import, and the result
    says so instead of claiming the raw input. The receipt is read once: the recorded
    hash and the parsed contents always come from the same bytes.
    """
    path = source.parent / RECEIPT_NAME
    if not path.is_file():
        return None
    data = _receipt_bytes(path)
    document = parse_receipt(data, path)
    entry = document["outputs"].get(source.name)
    lineage: dict[str, Any] = {
        "receipt": RECEIPT_NAME,
        "receipt_sha256": hashlib.sha256(data).hexdigest(),
    }
    if entry is None or entry["sha256"] != source_sha256:
        lineage["status"] = "source_differs_from_receipt"
        return lineage
    lineage["status"] = "matched"
    lineage["raw_source"] = document.get("source")
    lineage["import"] = document
    return lineage
