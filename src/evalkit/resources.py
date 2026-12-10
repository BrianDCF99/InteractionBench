"""Where the packaged evaluator resources live, and where writable outputs go.

The evaluator was a source checkout whose configs, web pages, tools and third-party viewer files sat
next to the package. They are now package data of the installed `evalkit` package, so every module
finds them relative to this file, wherever the wheel was installed (paths may contain spaces).

Nothing is ever written below the package. Writable locations are explicit and configurable:

- `site_root()`: the folder for built pages, exported curves and applied reports;
  `EVALKIT_SITE_ROOT`
  or `./site` in the current folder (the source checkout used `<checkout>/site`).
- `user_dir()`: your own interaction types written by the Library page; `EVALKIT_USER_DIR` or
  `./configs/user` in the current folder (the source checkout used `<checkout>/configs/user`).
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_DIR / "configs"
ROBOTS_DIR = CONFIG_DIR / "robots"
WEB_DIR = PACKAGE_DIR / "web"
PROTOTYPE_DIR = WEB_DIR / "metrics_prototype"
PRESETS_DIR = WEB_DIR / "presets"
TOOLS_DIR = PACKAGE_DIR / "tools"
THIRD_PARTY_DIR = PACKAGE_DIR / "third_party" / "ib_viewer"
SCENARIOS_DIR = PACKAGE_DIR / "scenarios"


def site_root() -> Path:
    """The writable folder for built pages and derived site data (see the module docstring)."""
    configured = os.environ.get("EVALKIT_SITE_ROOT")
    return Path(configured).expanduser() if configured else Path.cwd() / "site"


def user_dir() -> Path:
    """The writable folder for your own interaction types (see the module docstring)."""
    configured = os.environ.get("EVALKIT_USER_DIR")
    return Path(configured).expanduser() if configured else Path.cwd() / "configs" / "user"
