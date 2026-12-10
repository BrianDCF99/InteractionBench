"""GMR runs (gmr, gmr_partner, ...): native 59.94 fps, brought to the human rate by an explicit
stride."""

from __future__ import annotations

from .runs import convert_run

EXPECTED_FPS = 59.94


def convert(**kw):
    return convert_run(expected_fps=EXPECTED_FPS, **kw)
