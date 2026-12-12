"""Remove local file system paths from data the results server sends to a browser.

Saved records and reports can carry absolute paths: the setup and model locations in attempt
receipts, exception messages naming a file, solver settings with interpreter paths. The browser
only ever needs a file's name, so:

1. every known local folder (the home folder, the temporary folder, the Python installation and
   the folders the caller names, such as the configured run roots) is replaced by `…`, even when
   it contains spaces;
2. every remaining absolute POSIX path, `~/` path, Windows drive or UNC path and `file://` URI is
   reduced to `…/` and its last component.

Relative names, units such as `m/s` and the server's own URLs are kept.
"""

import os
import re
import sys
import tempfile
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

_STOP = r"\s\"'<>|;,()\[\]{}"
# An absolute POSIX path with at least two components (`/Users/a/b`, `~/x/y`), not preceded by a
# word character, dot or slash (so `m/s`, `1/2` and relative `a/b` stay as written).
_POSIX = re.compile(rf"(?<![\w./~:…-])~?/(?:[^{_STOP}/:]+/)+[^{_STOP}/:]*")
_WINDOWS = re.compile(
    rf"(?<![\w])(?:[A-Za-z]:|\\\\[^{_STOP}\\/]+)[\\/](?:[^{_STOP}\\/:]+[\\/])*[^{_STOP}\\/:]*"
)
_FILE_URI = re.compile(rf"file://[^{_STOP}]+")


def _last(match: re.Match[str]) -> str:
    text = match.group(0).rstrip("/\\")
    name = re.split(r"[\\/]", text)[-1] if text else ""
    return f"…/{name}" if name and name not in ("~", "…") else "…"


@lru_cache(maxsize=1)
def _default_roots() -> tuple[str, ...]:
    roots: set[str] = set()
    for value in (Path.home(), tempfile.gettempdir(), sys.prefix, sys.base_prefix, Path.cwd()):
        roots.update(_forms(value))
    return tuple(sorted(roots, key=len, reverse=True))


def _forms(value: str | os.PathLike[str]) -> set[str]:
    """The spellings of a folder that can appear in text: as given and resolved, with either
    separator. Folders shorter than four characters (`/`, `C:\\`) are never replaced whole."""
    forms = set()
    for path in {str(value), str(Path(value).resolve())}:
        for spelling in {path, path.replace("\\", "/")}:
            spelling = spelling.rstrip("/\\")
            if len(spelling) >= 4:
                forms.add(spelling)
    return forms


def _prefixes(roots: Iterable[str | os.PathLike[str]]) -> tuple[str, ...]:
    """Resolve configured spellings once per document, never once per field.

    Supplied roots are not cached across requests: a root's resolved spelling
    can change, so each new redaction observes it again.
    """
    known: set[str] = set(_default_roots())
    for root in roots:
        known.update(_forms(root))
    return tuple(sorted(known, key=len, reverse=True))


def _text(text: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if prefix in text:
            text = text.replace(prefix, "…")
    text = text.replace("…\\", "…/")
    text = _FILE_URI.sub(lambda m: _last(re.match(r"file://(.*)", m.group(0)) or m), text)
    text = _WINDOWS.sub(_last, text)
    return _POSIX.sub(_last, text)


def redact_text(text: str, roots: Iterable[str | os.PathLike[str]] = ()) -> str:
    """`text` with every local absolute path reduced (see the module docstring)."""
    return _text(text, _prefixes(roots))


def redact(value: Any, roots: Iterable[str | os.PathLike[str]] = ()) -> Any:
    """A copy of a JSON-like value with `redact_text` applied to every string (keys included)."""
    prefixes = _prefixes(roots)

    def walk(item: Any) -> Any:
        if isinstance(item, str):
            return _text(item, prefixes)
        if isinstance(item, dict):
            return {
                _text(key, prefixes) if isinstance(key, str) else key: walk(v)
                for key, v in item.items()
            }
        if isinstance(item, list | tuple):
            return [walk(child) for child in item]
        return item

    return walk(value)
