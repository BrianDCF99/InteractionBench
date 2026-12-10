"""Which off-screen OpenGL backend MuJoCo can use on this platform, for actionable messages.

Linux renders off screen through EGL (a GPU driver) or OSMesa (software); macOS through CGL and
Windows through WGL, MuJoCo's defaults there (EGL and OSMesa do not exist on them). The renderers
(`evalkit.tools.render_demo_frames`, `interactionbench.evaluation.frames`) say this when MuJoCo
cannot make a context, instead of a bare OpenGL error.
"""

from __future__ import annotations

import os
import sys


def backend_hint() -> str:
    """What MUJOCO_GL is now and what to use on this platform."""
    chosen = os.environ.get("MUJOCO_GL")
    if sys.platform.startswith("linux"):
        options = "MUJOCO_GL=egl (a GPU driver with EGL) or MUJOCO_GL=osmesa (software, libosmesa)"
    elif sys.platform == "darwin":
        options = "no MUJOCO_GL (macOS renders through CGL; egl and osmesa do not exist there)"
    else:
        options = "no MUJOCO_GL (Windows renders through WGL with a desktop OpenGL driver)"
    now = f"MUJOCO_GL is {chosen!r}" if chosen else "MUJOCO_GL is not set (MuJoCo's default)"
    return f"{now}; on {sys.platform} use {options}"
