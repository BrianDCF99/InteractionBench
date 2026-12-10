"""Shared, portable pieces of the embedded viewer builds (tools/build_ib_viewer3d.py,
tools/build_viewer3d.py): no shell, no Unix `patch`,
no platform-specific template folder. Pure Python standard library.

  * apply_patch(): applies the checked-in unified diff (third_party/ib_viewer/viewer.patch) to the
    COPIED viewer project. Strict: every
    context and removed line must match exactly (no fuzz); a hunk may only move when its exact text
    occurs once in the file. A mismatch
    raises PatchError naming the hunk and the first differing line. The original InteractionBench
    checkout is never written.
  * check_godot(): the Godot executable must report 4.4.1.stable (the viewer patch and the web
    template are pinned to it).
  * check_web_template(): the web export template given explicitly (web_nothreads_release.zip) must
    be a zip with godot.js and godot.wasm,
    single-threaded (its WebAssembly memory is not shared) and say 4.4.1.stable inside godot.wasm.
    A mismatch is an error, not a warning.
  * preset_text(): the export preset, with the template set through Godot 4.4's own option
    `custom_template/release`, so no XDG_DATA_HOME or
    per-OS template folder is needed. Paths are written with forward slashes and Godot string
    escapes (Windows paths, spaces, quotes).
  * export_web(): runs `godot --headless --path PROJECT --import`, then `--export-release Web
    OUT/index.html`, with argument lists (no shell).
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

PINNED_GODOT = "4.4.1.stable"
TEMPLATE_NAME = "web_nothreads_release.zip"
EXPORT_FILES = ("index.html", "index.js", "index.wasm", "index.pck")
PRESET = """[preset.0]
name="Web"
platform="Web"
runnable=true
export_filter="all_resources"
include_filter="*.json,*.bin"
export_path={export_path}

[preset.0.options]
custom_template/debug=""
custom_template/release={template}
variant/extensions_support=false
variant/thread_support=false
vram_texture_compression/for_desktop=true
html/canvas_resize_policy=2
html/focus_canvas_on_start=true
"""


class PatchError(RuntimeError):
    pass


class GodotError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------
# unified diff
@dataclass
class Hunk:
    header: str
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: list = field(default_factory=list)  # (tag, text): ' ' context, '-' removed, '+' added
    old_no_newline: bool = False
    new_no_newline: bool = False

    @property
    def old(self):
        return [t for tag, t in self.lines if tag in " -"]

    @property
    def new(self):
        return [t for tag, t in self.lines if tag in " +"]


@dataclass
class FilePatch:
    old_path: str
    new_path: str
    hunks: list = field(default_factory=list)


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_patch(text: str) -> list:
    """Unified diff -> [FilePatch]. Line endings of the patch file itself do not matter (CRLF
    checkouts are fine)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            files.append(
                FilePatch(ln[4:].split("\t")[0].strip(), lines[i + 1][4:].split("\t")[0].strip())
            )
            i += 2
            continue
        m = _HUNK.match(ln)
        if m:
            if not files:
                raise PatchError(f"patch line {i + 1}: a hunk before any '---'/'+++' file header")
            h = Hunk(
                ln, int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
            )
            i += 1
            n_old = n_new = 0
            last = None
            while i < len(lines) and (
                n_old < h.old_len or n_new < h.new_len or lines[i].startswith("\\")
            ):
                body = lines[i]
                if body.startswith("\\"):  # "\ No newline at end of file": about the line before it
                    if last == "-" or last == " ":
                        h.old_no_newline = True
                    if last == "+" or last == " ":
                        h.new_no_newline = True
                    i += 1
                    continue
                tag, txt = (body[0], body[1:]) if body else (" ", "")
                if tag not in " +-":
                    raise PatchError(
                        f"patch line {i + 1}: unexpected line "
                        f"inside hunk {h.header!r}: {body[:60]!r}"
                    )
                h.lines.append((tag, txt))
                n_old += tag in " -"
                n_new += tag in " +"
                last = tag
                i += 1
            if (n_old, n_new) != (h.old_len, h.new_len):
                raise PatchError(
                    f"hunk {h.header!r}: it declares {h.old_len}/{h.new_len} lines "
                    f"but holds {n_old}/{n_new}"
                )
            files[-1].hunks.append(h)
            continue
        i += 1  # "diff --git", "index ..." and other header lines
    if not files or not any(f.hunks for f in files):
        raise PatchError("no file changes found in the patch")
    return files


def _target(project: Path, path: str, strip: int) -> Path:
    parts = [p for p in path.split("/") if p]
    rel = parts[strip:]
    if not rel or any(p in ("..", ".") for p in rel) or Path(path).is_absolute() and strip == 0:
        raise PatchError(
            f"patch path {path!r} with {strip} leading components stripped "
            "does not name a file inside the project"
        )
    return project.joinpath(*rel)


def _apply_hunks(lines: list, final_newline: bool, fp: FilePatch, where: str):
    out, delta, floor, notes = list(lines), 0, 0, []
    for k, h in enumerate(fp.hunks, start=1):
        old, new = h.old, h.new
        want = (h.old_start - 1 if h.old_len else h.old_start) + delta
        if (
            0 <= want <= len(out) - len(old)
            and out[want : want + len(old)] == old
            and want >= floor
        ):
            at = want
        else:
            hits = (
                [q for q in range(floor, len(out) - len(old) + 1) if out[q : q + len(old)] == old]
                if old
                else []
            )
            if len(hits) != 1:
                got = out[want : want + len(old)] if 0 <= want < len(out) else []
                diff = next(
                    ((j, o, g) for j, (o, g) in enumerate(zip(old, got, strict=False)) if o != g),
                    None,
                )
                detail = (
                    f"line {want + diff[0] + 1} is {diff[2]!r}, the patch expects {diff[1]!r}"
                    if diff
                    else f"the file has {len(out)} lines"
                )
                raise PatchError(
                    f"{where}: hunk {k} {h.header!r} does not match the source ({detail}); "
                    + (
                        "its text occurs more than once, so where it belongs is ambiguous; "
                        if len(hits) > 1
                        else ""
                    )
                    + "the InteractionBench viewer differs from the one the patch was "
                    "made for (commit c5a12fa); refresh third_party/ib_viewer/viewer.patch"
                )
            at = hits[0]
            notes.append(
                f"hunk {k} applied {at - want:+d} lines from where the patch "
                "places it (exact text, unique match)"
            )
        touches_end = at + len(old) == len(out)
        out[at : at + len(old)] = new
        if touches_end:
            if (
                h.old_no_newline == final_newline and old
            ):  # the patch's idea of the file end must match the file
                raise PatchError(
                    f"{where}: hunk {k} disagrees with the source about the newline "
                    "at the end of the file"
                )
            final_newline = not h.new_no_newline
        delta += len(new) - len(old)
        floor = at + len(new)
    return out, final_newline, notes


def apply_patch(patch_file, project, strip: int = 3, dry_run: bool = False) -> list:
    """Apply `patch_file` inside `project` (paths in the patch with `strip` leading components
    removed, like `patch -pN`). Every file is checked
    before any is written. dry_run: check only. Returns notes (offsets). Line endings of each
    target file (LF or CRLF) are kept."""
    project = Path(project)
    files = parse_patch(Path(patch_file).read_text(encoding="utf-8"))
    results, notes = [], []
    for fp in files:
        if "/dev/null" in (fp.old_path, fp.new_path):
            raise PatchError(
                "the patch creates or deletes "
                f"{fp.new_path if fp.old_path == '/dev/null' else fp.old_path}; "
                "only changes to existing files are supported"
            )
        target = _target(project, fp.old_path, strip)
        if not target.is_file():
            raise PatchError(
                f"{target}: the file to patch does not exist (is --ib-repo an "
                "InteractionBench checkout?)"
            )
        raw = target.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise PatchError(f"{target}: not UTF-8 text ({e})") from e
        eol = "\r\n" if "\r\n" in text else "\n"
        body = text.replace("\r\n", "\n")
        final_newline = body.endswith("\n")
        lines = body[:-1].split("\n") if final_newline else body.split("\n")
        new_lines, nl, n = _apply_hunks(lines, final_newline, fp, str(target))
        results.append((target, eol.join(new_lines) + (eol if nl else ""), eol))
        notes += [f"{target.name}: {x}" for x in n]
    if not dry_run:
        for target, text, _ in results:
            target.write_bytes(text.encode("utf-8"))
    return notes


# ------------------------------------------------------------------------------------------------
# viewer source
def viewer_source(ib_repo=None) -> Path:
    """The InteractionBench Godot project whose COPY is patched and exported. None: the project
    packaged with the installed
    interactionbench (no checkout needed). A checkout: its src/interactionbench/godot (this
    repository), or integrations/godot
    (releases before the evaluator integration, such as c5a12fa). Read only: callers copy it before
    patching."""
    if ib_repo is None:
        from interactionbench.viewer_project import project_dir

        return project_dir()
    repo = Path(ib_repo).expanduser()
    for rel in (("src", "interactionbench", "godot"), ("integrations", "godot")):
        if (repo.joinpath(*rel) / "viewer.gd").is_file():
            return repo.joinpath(*rel)
    return repo / "src" / "interactionbench" / "godot"


# ------------------------------------------------------------------------------------------------
# Godot
def godot_executable(path) -> Path:
    """The program to run, as an ABSOLUTE path: a file path (a relative one is relative to the
    current folder), the macOS Godot.app bundle (its
    program is Contents/MacOS/Godot), or a command name found on PATH. Absolute because the build
    steps run with another current folder
    (tools/ib_demo.py starts them in the repository), where a relative path or a relative PATH
    entry would name another file or none.
    Symlinks are kept as given (os.path.abspath, not resolve)."""
    p = Path(path).expanduser()
    if p.is_dir() and p.suffix == ".app":
        p = p / "Contents" / "MacOS" / "Godot"
    if not p.is_file():
        import shutil

        found = shutil.which(str(Path(path).expanduser()))
        if not found:
            raise GodotError(
                f"Godot executable not found: {path} (no such file or Godot.app "
                f"bundle from {Path.cwd()}, and no such command on PATH)"
            )
        p = Path(found)
    return Path(os.path.abspath(p))


def godot_version(exe: Path, timeout: float = 120) -> str:
    try:
        cp = subprocess.run(
            [str(exe), "--version"], capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GodotError(f"cannot run {exe} --version: {e}") from e
    for ln in (cp.stdout or "").splitlines() + (cp.stderr or "").splitlines():
        if re.match(r"^\s*\d+\.\d+(?:\.\d+)?\.[A-Za-z0-9_]+", ln):
            return ln.strip()
    hint = (
        " On Windows use the console build "
        "(Godot_v4.4.1-stable_win64_console.exe), which prints to the terminal."
        if os.name == "nt"
        else ""
    )
    raise GodotError(f"{exe} --version printed no version (exit {cp.returncode}).{hint}")


def check_godot(path) -> tuple:
    """(executable, version) or GodotError when it is not Godot 4.4.1.stable."""
    exe = godot_executable(path)
    v = godot_version(exe)
    if not (v == PINNED_GODOT or v.startswith(PINNED_GODOT + ".")):
        raise GodotError(
            f"{exe} is Godot {v}; this build is pinned to {PINNED_GODOT} (the "
            "viewer patch and the single-threaded web template are made for it). "
            "Download Godot 4.4.1-stable for your platform from the official "
            "Godot archive and pass it with --godot"
        )
    return exe, v


# ------------------------------------------------------------------------------------------------
# web template
def _leb(f) -> int:
    result = shift = 0
    while True:
        b = f.read(1)
        if not b:
            raise EOFError("truncated LEB128")
        result |= (b[0] & 0x7F) << shift
        shift += 7
        if not b[0] & 0x80:
            return result


def _limits_shared(f) -> bool:
    flag = f.read(1)[0]
    _leb(f)
    if flag & 0x01:
        _leb(f)
    return bool(flag & 0x02)


def wasm_memory_shared(stream) -> bool | None:
    """True when the module's memory (imported or defined) is shared, as in a thread-enabled build;
    None when it has no memory.
    Reads the module header, the import section (2) and the memory section (5) only."""
    if stream.read(4) != b"\0asm":
        raise ValueError("not a WebAssembly module")
    stream.read(4)
    shared = None
    while True:
        head = stream.read(1)
        if not head:
            return shared
        sid, size = head[0], _leb(stream)
        if sid == 2:
            sec = io.BytesIO(stream.read(size))
            for _ in range(_leb(sec)):
                for _ in range(2):
                    sec.read(_leb(sec))
                kind = sec.read(1)[0]
                if kind == 0x00:
                    _leb(sec)
                elif kind == 0x01:
                    sec.read(1)
                    _limits_shared(sec)
                elif kind == 0x02:
                    shared = bool(shared) or _limits_shared(sec)
                elif kind == 0x03:
                    sec.read(2)
                elif kind == 0x04:
                    sec.read(1)
                    _leb(sec)
                else:
                    raise ValueError(f"unknown import kind {kind}")
        elif sid == 5:
            sec = io.BytesIO(stream.read(size))
            for _ in range(_leb(sec)):
                shared = bool(shared) or _limits_shared(sec)
            return shared
        elif sid in (10, 11):  # code / data: memory would have come before
            return shared
        else:
            stream.read(size)


def _contains(stream, needle: bytes, chunk: int = 1 << 20) -> bool:
    tail = b""
    while True:
        block = stream.read(chunk)
        if not block:
            return False
        if needle in tail + block:
            return True
        tail = block[-(len(needle) - 1) :]


def check_web_template(path) -> dict:
    """Checks for the web export template (see the module docstring). Returns what was found;
    raises GodotError on a mismatch."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise GodotError(
            f"web export template not found: {p} (it is {TEMPLATE_NAME} from "
            f"the official Godot {PINNED_GODOT} export templates)"
        )
    try:
        z = zipfile.ZipFile(p)
    except zipfile.BadZipFile as e:
        raise GodotError(
            f"{p} is not a zip file ({e}); pass {TEMPLATE_NAME} itself, not "
            "the .tpz bundle or a folder"
        ) from e
    with z:
        names = set(z.namelist())
        missing = [n for n in ("godot.js", "godot.wasm") if n not in names]
        if missing:
            raise GodotError(
                f"{p} is not a Godot web export template: it lacks {', '.join(missing)}"
            )
        with z.open("godot.wasm") as f:
            try:
                shared = wasm_memory_shared(f)
            except (ValueError, EOFError, IndexError) as e:
                raise GodotError(f"{p}: cannot read godot.wasm ({e})") from e
        if shared is None:
            raise GodotError(
                f"{p}: godot.wasm declares no memory, so whether it is the "
                "single-threaded template cannot be told"
            )
        if shared:
            raise GodotError(
                f"{p} is a thread-enabled web template (shared WebAssembly "
                "memory); this build needs the single-threaded "
                f"{TEMPLATE_NAME} (the page serves no cross-origin-isolation headers)"
            )
        with z.open("godot.wasm") as f:
            ok = _contains(f, PINNED_GODOT.encode())
        if not ok:
            raise GodotError(
                f"{p}: godot.wasm does not identify itself as Godot "
                f"{PINNED_GODOT}; use {TEMPLATE_NAME} from the {PINNED_GODOT} "
                "export templates"
            )
    return {
        "path": str(p),
        "single_threaded": True,
        "version": PINNED_GODOT,
        "members": sorted(names),
    }


def legacy_template(templates_home) -> Path:
    """The old --templates-home layout (an XDG data folder):
    <home>/godot/export_templates/4.4.1.stable/web_nothreads_release.zip."""
    return (
        Path(templates_home).expanduser()
        / "godot"
        / "export_templates"
        / PINNED_GODOT
        / TEMPLATE_NAME
    )


# ------------------------------------------------------------------------------------------------
# export
def godot_string(value: str) -> str:
    """A Godot config-file string literal: backslash and double quote escaped. Control characters
    are refused."""
    if any(ord(c) < 32 for c in value):
        raise GodotError(
            f"a path with control characters cannot be written into an export preset: {value!r}"
        )
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def preset_text(export_path, template) -> str:
    """export_presets.cfg for the web build: absolute, forward-slash paths (C:/... on Windows),
    escaped."""
    return PRESET.format(
        export_path=godot_string(Path(export_path).resolve().as_posix()),
        template=godot_string(Path(template).resolve().as_posix()),
    )


def _tail(cp) -> str:
    text = ((cp.stdout or "") + "\n" + (cp.stderr or "")).strip().splitlines()
    return "\n".join(text[-25:])


def export_web(godot, project, out_dir, template, timeout: float = 1800) -> None:
    """Write the preset, import the project, export the web build into out_dir (which must exist
    and be empty)."""
    project, out_dir = Path(project), Path(out_dir)
    (project / "export_presets.cfg").write_text(
        preset_text(out_dir / "index.html", template), encoding="utf-8"
    )
    for args in (
        ["--import"],
        ["--export-release", "Web", (out_dir / "index.html").resolve().as_posix()],
    ):  # forward slashes on every OS
        cmd = [str(godot), "--headless", "--path", str(project), *args]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise GodotError(f"Godot {' '.join(args)} took longer than {timeout:g} s") from e
        if cp.returncode != 0:
            raise GodotError(f"Godot {' '.join(args)} failed (exit {cp.returncode}):\n{_tail(cp)}")
    missing = [n for n in EXPORT_FILES if not (out_dir / n).is_file()]
    if missing:
        raise GodotError(
            f"Godot reported success but {out_dir} lacks {', '.join(missing)}:\n{_tail(cp)}"
        )


def main(argv=None) -> int:
    """PATCH PROJECT: dry-run the patch against a Godot project folder (a quick check); exit 1 with
    the reason when it does not apply."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args in (["-h"], ["--help"]):
        print("usage: python -m evalkit.tools.ib_godot PATCH PROJECT\n\n" + main.__doc__)
        return 0
    if len(args) != 2:
        print("usage: python -m evalkit.tools.ib_godot PATCH PROJECT", file=sys.stderr)
        return 2
    try:
        print("\n".join(apply_patch(args[0], args[1], dry_run=True)) or "the patch applies exactly")
    except PatchError as e:
        print(str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # python -m evalkit.tools.ib_godot PATCH PROJECT
    raise SystemExit(main())
