"""The browser 3D viewer of the results page: one generic Godot web build for every run.

The evaluator's web viewer (`evalkit.third_party.ib_viewer`) is InteractionBench's own Godot pose
viewer, patched for the browser and exported with the run's replays packaged inside, so it needed a
new Godot export for every set of runs. The results server instead uses one build made once at
setup, which loads the replay a page names from the server:

1. copy the viewer project installed with this package (`interactionbench/godot`);
2. apply the evaluator's `viewer.patch` unchanged (web entry point, JavaScript bridge, closer
   camera) with its strict applier (`evalkit.tools.ib_godot.apply_patch`);
3. apply `web_runtime/runtime.patch`: a replay that is not packaged is fetched from
   `data/<name>.json` beside the page, with the model's meshes from `data/<name>.glb` when the
   server has them;
4. export it with Godot 4.4.1 and the single-threaded web template, both checked exactly as the
   evaluator's build checks them (`check_godot`, `check_web_template`).

The build goes into a folder named by the digest of everything it depends on (project files,
both patches, template bytes, Godot version), assembled in a staging folder and published
atomically with `runtime.json`: the identities and every file's SHA-256. The results server uses a
build only after verifying that manifest.
"""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..api import InteractionBenchError
from ..files import file_hash, publish_directory
from ..locks import file_lock

SCHEMA = "interactionbench.web-viewer.v1"
MANIFEST = "runtime.json"
RUNTIME_PATCH = Path(__file__).resolve().parent / "web_runtime" / "runtime.patch"
BUILD_TIMEOUT_S = 1800.0
# The files a page may load from a build; the export writes these (and nothing else is served).
SERVED_SUFFIXES = (".html", ".js", ".wasm", ".pck", ".png", ".ico", ".svg")


class WebViewerError(InteractionBenchError):
    """The browser viewer cannot be built or the given build is not a valid one."""


def runtime_root() -> Path:
    from ..viewer_project import cache_root

    return cache_root() / "web-viewer"


def _legacy_patch() -> Path:
    from evalkit.resources import THIRD_PARTY_DIR

    return THIRD_PARTY_DIR / "viewer.patch"


# The parts of a build's identity that this installation decides: a build made from another
# viewer project or patch speaks another protocol to the page and the server (an older build would
# not load saved scenes, for example), so only a build with this installation's code is used.
CODE_KEYS = ("project_sha256", "viewer_patch_sha256", "runtime_patch_sha256")
IDENTITY_KEYS = (*CODE_KEYS, "template_sha256", "godot")


def installed_identity() -> dict[str, str]:
    """The code identity of the viewer this installation would build (see `CODE_KEYS`)."""
    from ..viewer_project import project_digest

    return {
        "project_sha256": project_digest(),
        "viewer_patch_sha256": file_hash(_legacy_patch()),
        "runtime_patch_sha256": file_hash(RUNTIME_PATCH),
    }


def identity_digest(identity: dict[str, Any]) -> str:
    """The build ID of an identity: a digest of every part but the ID itself."""
    parts = {key: identity[key] for key in IDENTITY_KEYS}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def build_identity(godot_version: str, template: Path) -> dict[str, Any]:
    """Everything the build depends on, with a digest naming its folder."""
    identity: dict[str, Any] = {
        **installed_identity(),
        "template_sha256": file_hash(template),
        "godot": godot_version,
    }
    return {**identity, "build_id": identity_digest(identity)}


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def identity_problem(identity: Any) -> str | None:
    """Why a manifest's identity is not a build identity; None when it is one."""
    if not isinstance(identity, dict):
        return "its identity is not an object"
    for key in (*CODE_KEYS, "template_sha256"):
        if not _sha256(identity.get(key)):
            return f"its identity has no {key}"
    if not isinstance(identity.get("godot"), str) or not identity["godot"]:
        return "its identity names no Godot version"
    if identity.get("build_id") != identity_digest(identity):
        return "its build_id does not match its identity"
    return None


def compatibility_problem(identity: dict[str, Any]) -> str | None:
    """Why a verified build cannot serve this installation's pages; None when it can."""
    installed = installed_identity()
    stale = [key for key in CODE_KEYS if identity.get(key) != installed[key]]
    if not stale:
        return None
    return (
        f"it was built from another version of the viewer ({', '.join(stale)} differ from this "
        "installation); build it again with `interactionbench web-viewer`"
    )


def check_inputs(godot: str | Path, template: Path) -> dict[str, Any]:
    """Check the Godot executable (4.4.1) and the single-threaded web template; return what was
    found. Raises WebViewerError with the evaluator's own explanation."""
    from evalkit.tools.ib_godot import GodotError, check_godot, check_web_template

    try:
        executable, found_version = check_godot(godot)
        template_info = check_web_template(Path(template).expanduser().resolve())
    except GodotError as error:
        raise WebViewerError(str(error)) from error
    return {"godot": str(executable), "version": found_version, "template": template_info}


def build_web_viewer(
    godot: str | Path, template: Path, out: Path | None = None, *, check: bool = False
) -> str:
    """Build (or find, when an identical build exists) the generic browser viewer; return its
    folder. With `check`, only check the inputs and print what would be built."""
    template = Path(template).expanduser().resolve()
    found = check_inputs(godot, template)
    identity = build_identity(found["version"], template)
    target = (
        Path(out).expanduser().resolve()
        if out is not None
        else runtime_root() / identity["build_id"]
    )
    if check:
        return json.dumps({"status": "inputs ok", "would_build": str(target), **identity}, indent=2)
    existing = verify_runtime(target, required=False)
    if existing is not None and existing["identity"] == identity:
        return str(target)
    occupied = (
        any(target.iterdir()) if target.is_dir() and not target.is_symlink() else target.exists()
    )
    if occupied or target.is_symlink():
        raise WebViewerError(
            f"{target} exists and is not an identical viewer build; choose another --out"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target.parent / f".{target.name}.lock", BUILD_TIMEOUT_S, "Another build"):
        existing = verify_runtime(target, required=False)
        if existing is not None and existing["identity"] == identity:
            return str(target)
        staging = Path(tempfile.mkdtemp(prefix=".web-viewer-", dir=target.parent))
        try:
            _build(found["godot"], template, staging, identity)
            if target.is_dir() and not any(target.iterdir()):
                target.rmdir()
            publish_directory(staging / "build", target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    verify_runtime(target)
    return str(target)


def _build(godot: str, template: Path, staging: Path, identity: dict[str, Any]) -> None:
    from evalkit.tools.ib_godot import GodotError, PatchError, apply_patch, export_web

    from ..viewer_project import PROJECT_FILES, project_dir

    project, build = staging / "project", staging / "build"
    project.mkdir()
    build.mkdir()
    source = project_dir()
    for name in PROJECT_FILES:
        shutil.copyfile(source / name, project / name)
    try:
        apply_patch(_legacy_patch(), project, strip=3)
        apply_patch(RUNTIME_PATCH, project, strip=1)
        export_web(godot, project, build, template, timeout=BUILD_TIMEOUT_S)
    except (GodotError, PatchError) as error:
        raise WebViewerError(str(error)) from error
    files = {
        path.name: file_hash(path)
        for path in sorted(build.iterdir())
        if path.is_file() and path.suffix in SERVED_SUFFIXES
    }
    manifest = {"schema": SCHEMA, "identity": identity, "files": files}
    (build / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify_runtime(folder: Path, *, required: bool = True) -> dict[str, Any] | None:
    """The manifest of a valid build folder: schema, a build identity (`identity_problem`), the
    four export files and every listed file's hash. None (or WebViewerError when `required`)
    otherwise; a malformed manifest of any JSON shape is refused the same way, never raised as
    another error. Whether the build suits this installation is `compatibility_problem`."""
    folder = Path(folder)
    problem, manifest = _runtime_problem(folder)
    if problem is None:
        return manifest
    if required:
        raise WebViewerError(f"{folder.name} is not a valid browser viewer build: {problem}")
    return None


def _runtime_problem(folder: Path) -> tuple[str | None, dict[str, Any] | None]:
    """(None, manifest) for a valid build; (the problem, None) otherwise."""
    if folder.is_symlink() or not folder.is_dir():
        return "no such folder", None
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{MANIFEST} is missing or unreadable", None
    problem = _manifest_problem(folder, manifest)
    return (problem, None) if problem is not None else (None, manifest)


def _manifest_problem(folder: Path, manifest: Any) -> str | None:
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        return f"{MANIFEST} is not {SCHEMA}"
    files = manifest.get("files")
    if not isinstance(files, dict):
        return f"{MANIFEST} lists no files"
    problem = identity_problem(manifest.get("identity"))
    if problem is not None:
        return problem
    for name in ("index.html", "index.js", "index.wasm", "index.pck"):
        if name not in files:
            return f"it lacks {name}"
    for name, digest in files.items():
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or name.startswith(".")
            or Path(name).suffix not in SERVED_SUFFIXES
            or not _sha256(digest)
        ):
            return f"{MANIFEST} lists an invalid file entry {str(name)[:60]!r}"
        path = folder / name
        if path.is_symlink() or not path.is_file():
            return f"{name} is missing"
        if file_hash(path) != digest:
            return f"{name} changed after the build"
    return None


BUILD_HINT = (
    "run `interactionbench web-viewer --godot GODOT --web-template web_nothreads_release.zip` "
    "once (Godot 4.4.1); the 3D panes fall back to rendered frames until then"
)


def find_web_viewer(explicit: Path | None = None) -> tuple[Path | None, str]:
    """(build folder, note).

    An explicit build (`--web-viewer`) must be valid and made from this installation's viewer
    code (`compatibility_problem`); otherwise WebViewerError says why. Without one, the newest
    valid, compatible build in the cache is used; builds of another viewer version (left by an
    earlier installation) are never chosen, and the note says so when only such builds exist."""
    if explicit is not None:
        folder = Path(explicit).expanduser().resolve()
        manifest = verify_runtime(folder)
        assert manifest is not None
        problem = compatibility_problem(manifest["identity"])
        if problem is not None:
            raise WebViewerError(f"{folder.name} cannot serve this installation's pages: {problem}")
        return folder, "the browser viewer build given with --web-viewer"
    root = runtime_root()
    candidates, stale = [], 0
    if root.is_dir() and not root.is_symlink():
        for folder in root.iterdir():
            if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
                continue
            manifest = verify_runtime(folder, required=False)
            if manifest is None:
                continue
            if compatibility_problem(manifest["identity"]) is not None:
                stale += 1
                continue
            candidates.append((folder.stat().st_mtime, folder.name, folder))
    if candidates:
        return max(candidates)[2], "the newest browser viewer build in the cache"
    if stale:
        return None, (
            f"the {stale} browser viewer build(s) in the cache were made from another version of "
            f"the viewer and are not used: {BUILD_HINT}"
        )
    return None, f"no browser viewer build: {BUILD_HINT}"
