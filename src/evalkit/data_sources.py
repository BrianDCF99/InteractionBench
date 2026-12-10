"""The motion capture sources the Library page lists (configs/data_sources.yaml). Read-only."""

from __future__ import annotations

from pathlib import Path

import yaml

from .resources import CONFIG_DIR

SOURCES = CONFIG_DIR / "data_sources.yaml"


def data_sources(path=None) -> list:
    """[{name, skeleton, fps, basis}]; each needs a name, a skeleton and a positive frame rate."""
    out = (yaml.safe_load(Path(path or SOURCES).read_text(encoding="utf-8")) or {}).get(
        "sources"
    ) or []
    for s in out:
        if not (
            s.get("name")
            and s.get("skeleton")
            and isinstance(s.get("fps"), (int, float))
            and s["fps"] > 0
        ):
            raise ValueError(
                f"data source {s.get('name')!r} needs a name, a skeleton and a frame rate above 0"
            )
    if len({s["name"] for s in out}) != len(out):
        raise ValueError("a data source is listed twice")
    return [{"basis": "", **s} for s in out]
