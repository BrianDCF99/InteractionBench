"""OmniRetarget runs (omni, omni_partner, omni_sticking-off, ...): native 30 fps, stride 1.

The original retargeter loaded holosoma's own G1 model (see provenance.meta.p1_model_loaded); link
positions here come from the MJCF the caller passes, the same one used for GMR, so methods share one
link definition. Whether that MJCF's body origins coincide with holosoma's model is not verified."""

from __future__ import annotations

from .runs import convert_run

EXPECTED_FPS = 30.0


def convert(**kw):
    return convert_run(expected_fps=EXPECTED_FPS, **kw)
