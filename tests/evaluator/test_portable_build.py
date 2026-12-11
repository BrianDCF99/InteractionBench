"""The portable build pieces (tools/ib_godot.py, tools/ib_demo.py, tools/ib_manifest.verify,
tools/build_ib_viewer3d.outcome_frames): the strict
Python patch, the Godot preset escaping, the Godot / web-template checks, the launcher's
write-nothing check mode, and serving a built page without
Godot, MuJoCo or an InteractionBench checkout. Everything here is synthetic: no Godot, no template
download, no InteractionBench file.
The viewer.gd used here is MADE from the checked-in patch itself (its old-side lines at the right
line numbers, filler elsewhere)."""

import importlib.util
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest
from evaluator_paths import PKG as ROOT

from evalkit.tools import ib_godot as GW

PATCH = ROOT / "third_party" / "ib_viewer" / "viewer.patch"
_MISSING = [m for m in ("trimesh", "scipy") if importlib.util.find_spec(m) is None]
needs_web_extra = pytest.mark.skipif(
    bool(_MISSING),
    reason=f'the ib-web extra is not installed (missing: {", ".join(_MISSING)}); pip install -e ".[ib-web]"',  # noqa: E501 (retained literal/expectation)
)
SPACES = "dir with spaces #1 %20"  # spaces, a hash and a percent sign in every path below


# ------------------------------------------------------------------------------------------------
# patch
def viewer_from_patch(folder: Path, eol="\n") -> Path:
    """A synthetic integrations/godot/viewer.gd the checked-in patch applies to: each hunk's old
    lines at its old line numbers."""
    fp = GW.parse_patch(PATCH.read_text(encoding="utf-8"))[0]
    n = max(h.old_start + h.old_len for h in fp.hunks) + 5
    lines = [f"# filler line {i + 1}" for i in range(n)]
    for h in fp.hunks:
        lines[h.old_start - 1 : h.old_start - 1 + h.old_len] = h.old
    target = folder / "integrations" / "godot" / "viewer.gd"
    target.parent.mkdir(parents=True)
    target.write_bytes((eol.join(lines) + eol).encode("utf-8"))
    return target


def test_the_checked_in_patch_parses_and_applies_to_a_copy_only(tmp_path):
    fp = GW.parse_patch(PATCH.read_text(encoding="utf-8"))
    assert (
        len(fp) == 1
        and fp[0].old_path == "a/integrations/godot/viewer.gd"
        and len(fp[0].hunks) == 12
    )
    src = viewer_from_patch(tmp_path / SPACES / "ib")
    before = src.read_bytes()
    assert (
        GW.apply_patch(PATCH, src.parent, strip=3, dry_run=True) == []
        and src.read_bytes() == before
    )  # dry run: exact, nothing written
    copy = tmp_path / SPACES / "copy"
    shutil.copytree(src.parent, copy)
    GW.apply_patch(PATCH, copy, strip=3)
    out = (copy / "viewer.gd").read_text(encoding="utf-8")
    assert src.read_bytes() == before  # the original is never written
    assert (
        "start_frame := -1" in out
        and "_register_bridge()" in out
        and out.count("\n") == before.count(b"\n") + sum(h.new_len - h.old_len for h in fp[0].hunks)
    )
    with pytest.raises(
        GW.PatchError, match="does not match"
    ):  # already patched: refused, not doubled
        GW.apply_patch(PATCH, copy, strip=3)


def test_crlf_sources_and_a_crlf_patch_file(tmp_path):
    src = viewer_from_patch(tmp_path / "ib", eol="\r\n")
    crlf_patch = tmp_path / "viewer.patch"
    crlf_patch.write_bytes(
        PATCH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    )  # as a Windows checkout may hold it
    GW.apply_patch(crlf_patch, src.parent, strip=3)
    data = src.read_bytes()
    assert b"start_frame := -1" in data and data.count(b"\n") == data.count(
        b"\r\n"
    )  # the file keeps its CRLF endings


def small_patch(tmp_path, body, name="f.txt"):
    p = tmp_path / "x.patch"
    p.write_text(f"--- a/{name}\n+++ b/{name}\n" + body, encoding="utf-8")
    return p


def test_strict_matching_offsets_ambiguity_and_paths(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    f = proj / "f.txt"
    hunk = "@@ -2,2 +2,2 @@\n a\n-b\n+B\n"
    f.write_text("x\na\nb\nz\n")
    GW.apply_patch(small_patch(tmp_path, hunk), proj, strip=1)
    assert f.read_text() == "x\na\nB\nz\n"
    f.write_text(
        "new\nx\na\nb\nz\n"
    )  # one line moved down: exact text, unique -> applied, reported
    notes = GW.apply_patch(small_patch(tmp_path, hunk), proj, strip=1)
    assert f.read_text() == "new\nx\na\nB\nz\n" and "+1 lines" in notes[0]
    f.write_text("a\nb\nq\na\nb\n")  # not where it belongs and twice elsewhere: ambiguous
    with pytest.raises(GW.PatchError, match="more than once"):
        GW.apply_patch(small_patch(tmp_path, hunk), proj, strip=1)
    f.write_text("x\na\nc\nz\n")  # changed source: refused with the differing line
    with pytest.raises(GW.PatchError, match=r"line 3 is 'c', the patch expects 'b'"):
        GW.apply_patch(small_patch(tmp_path, hunk), proj, strip=1)
    assert f.read_text() == "x\na\nc\nz\n"
    with pytest.raises(GW.PatchError, match="inside the project"):
        GW.apply_patch(small_patch(tmp_path, hunk, name="../outside.txt"), proj, strip=1)
    (tmp_path / "new.patch").write_text("--- /dev/null\n+++ b/n.txt\n@@ -0,0 +1 @@\n+n\n")
    with pytest.raises(GW.PatchError, match="creates or deletes"):
        GW.apply_patch(tmp_path / "new.patch", proj, strip=1)


def test_no_newline_at_end_of_file(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "f.txt").write_bytes(b"a\nb")
    GW.apply_patch(
        small_patch(tmp_path, "@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n+c\n"),
        proj,
        strip=1,
    )
    assert (proj / "f.txt").read_bytes() == b"a\nc\n"
    (proj / "f.txt").write_bytes(b"a\nb\n")  # the patch says "no newline", the file has one
    with pytest.raises(GW.PatchError, match="newline at the end"):
        GW.apply_patch(
            small_patch(tmp_path, "@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n+c\n"),
            proj,
            strip=1,
        )


# ------------------------------------------------------------------------------------------------
# preset
def unescape(lit):
    assert lit[0] == lit[-1] == '"'
    return re.sub(r'\\(["\\])', r"\1", lit[1:-1])


def test_preset_paths_are_absolute_forward_slash_and_escaped(tmp_path):
    out, tpl = (
        tmp_path / SPACES / "out 'q' é",
        tmp_path / SPACES / "web_nothreads_release.zip",
    )  # (a double quote is escaped below; Windows forbids it in names)
    text = GW.preset_text(out / "index.html", tpl)
    lit = dict(re.findall(r'^(export_path|custom_template/release)=(".*")$', text, re.M))
    assert (
        unescape(lit["export_path"]) == (out / "index.html").resolve().as_posix()
        and unescape(lit["custom_template/release"]) == tpl.resolve().as_posix()
    )
    assert "variant/thread_support=false" in text and 'custom_template/debug=""' in text
    assert GW.godot_string('C:/Users/A "B"\\x.zip') == '"C:/Users/A \\"B\\"\\\\x.zip"'
    assert (
        unescape(GW.godot_string("C:/Users/Ana María/Godot templates/web_nothreads_release.zip"))
        == "C:/Users/Ana María/Godot templates/web_nothreads_release.zip"
    )
    with pytest.raises(GW.GodotError, match="control characters"):
        GW.godot_string("a\nb")


# ------------------------------------------------------------------------------------------------
# Godot and template
def fake_run(stdout):
    return lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout, "")


def test_godot_version_must_be_4_4_1(tmp_path, monkeypatch):
    exe = tmp_path / "Godot.app" / "Contents" / "MacOS" / "Godot"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert (
        GW.godot_executable(tmp_path / "Godot.app") == exe
    )  # the macOS bundle resolves to its program
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.4.1.stable.official.49a5bc7b6\n"))
    assert GW.check_godot(exe)[1] == "4.4.1.stable.official.49a5bc7b6"
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.3.stable.official.77dcf97d8\n"))
    with pytest.raises(GW.GodotError, match="pinned to 4.4.1.stable"):
        GW.check_godot(exe)
    monkeypatch.setattr(GW.subprocess, "run", fake_run(""))
    with pytest.raises(GW.GodotError, match="printed no version"):
        GW.check_godot(exe)
    with pytest.raises(GW.GodotError, match="not found"):
        GW.godot_executable(tmp_path / "no-godot-here")


def leb(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def section(sid, payload):
    return bytes([sid]) + leb(len(payload)) + payload


def wasm(shared=False, version=b"4.4.1.stable.official.49a5bc7b6", imported=True):
    limits = b"\x03" + leb(1) + leb(2) if shared else b"\x00" + leb(1)

    def name(s):
        return leb(len(s)) + s

    mem = (
        section(2, leb(1) + name(b"env") + name(b"memory") + b"\x02" + limits)
        if imported
        else section(5, leb(1) + limits)
    )
    return b"\0asm\x01\0\0\0" + mem + section(0, name(b"x") + b"Godot Engine v" + version)


def template(path: Path, members=None, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n, data in (
            members or {"godot.js": b"// js", "godot.wasm": wasm(**kw), "godot.html": b"<html>"}
        ).items():
            z.writestr(n, data)
    return path


def test_the_web_template_must_be_single_threaded_4_4_1(tmp_path):
    good = template(tmp_path / SPACES / "web_nothreads_release.zip")
    assert GW.check_web_template(good)["single_threaded"]
    assert GW.check_web_template(template(tmp_path / "defined.zip", imported=False))[
        "single_threaded"
    ]  # memory defined in the module, not imported
    with pytest.raises(GW.GodotError, match="thread-enabled"):
        GW.check_web_template(template(tmp_path / "web_release.zip", shared=True))
    with pytest.raises(GW.GodotError, match="does not identify itself as Godot 4.4.1"):
        GW.check_web_template(template(tmp_path / "old.zip", version=b"4.3.stable.official"))
    with pytest.raises(GW.GodotError, match="lacks godot.wasm"):
        GW.check_web_template(template(tmp_path / "half.zip", members={"godot.js": b""}))
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(GW.GodotError, match="not a zip"):
        GW.check_web_template(tmp_path / "bad.zip")
    assert (
        GW.legacy_template(tmp_path / "xdg")
        == tmp_path
        / "xdg"
        / "godot"
        / "export_templates"
        / "4.4.1.stable"
        / "web_nothreads_release.zip"
    )


def test_wasm_memory_reader():
    assert (
        GW.wasm_memory_shared(io.BytesIO(wasm())) is False
        and GW.wasm_memory_shared(io.BytesIO(wasm(shared=True))) is True
    )
    assert GW.wasm_memory_shared(io.BytesIO(b"\0asm\x01\0\0\0")) is None
    with pytest.raises(ValueError):
        GW.wasm_memory_shared(io.BytesIO(b"PK\x03\x04"))


# ------------------------------------------------------------------------------------------------
# manifest, launcher
def runs_folder(base: Path, **fixture):
    """A manifest folder with one synthetic run (the fixtures of test_ib_adapter /
    test_ib_physics), relative paths with spaces."""
    from test_ib_adapter import MODEL, write_fixture
    from test_ib_physics import write_outcome

    d = write_fixture(base / "clip 999", **fixture)
    write_outcome(base / "outcomes" / "gmr pd", d)
    man = {
        "retargeters": ["gmr"],
        "controllers": ["pd"],
        "missing": {},
        "runs": [
            {
                "clip": "999",
                "retargeter": "gmr",
                "import": "clip 999/run/import",
                "model": "clip 999/run/" + MODEL.as_posix(),
                "outcomes": ["outcomes/gmr pd"],
            }
        ],
    }
    (base / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return base / "manifest.json"


def test_manifest_paths_are_relative_to_the_manifest_and_the_lineage_verifies(
    tmp_path, monkeypatch
):
    from evalkit.tools import ib_manifest

    mp = runs_folder(tmp_path / SPACES)
    monkeypatch.chdir(tmp_path)  # not the manifest's folder
    man = ib_manifest.load(mp)
    assert man["runs"][0]["model"] == (
        tmp_path / SPACES / "clip 999" / "run" / "model" / "g1.xml"
    ).resolve() and list(man["runs"][0]["outcomes"]) == ["pd"]
    v = ib_manifest.verify(man)
    assert v[0]["outcomes"] == ["pd"] and len(v[0]["model_bundle_sha256"]) == 64
    import sqlite3

    db = tmp_path / SPACES / "outcomes" / "gmr pd" / "run.sqlite3"
    con = sqlite3.connect(db)
    m = json.loads(con.execute("select manifest from run").fetchone()[0])
    m["reference_sha256"] = "ee" * 32
    con.execute("update run set manifest = ?", (json.dumps(m),))
    con.commit()
    con.close()
    with pytest.raises(SystemExit, match="clip 999 gmr: outcome .* manifest says it ran reference"):
        ib_manifest.verify(ib_manifest.load(mp))


def snapshot(folder: Path):
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*"))


def launcher_args(base: Path, **over):
    args = {
        "--manifest": base / "runs" / "manifest.json",
        "--work": base / "work area",
        "--ib-repo": base / "Interaction Bench",
        "--godot": base / "Godot 4.4.1" / "godot",
        "--web-template": base / "templates" / "web_nothreads_release.zip",
        **over,
    }
    return ["check", *[str(x) for kv in args.items() for x in kv]]


@needs_web_extra
def test_check_mode_passes_on_good_inputs_and_writes_nothing(tmp_path, monkeypatch, capsys):
    from evalkit.tools import ib_demo

    base = tmp_path / SPACES
    runs_folder(base / "runs")
    viewer_from_patch(base / "Interaction Bench")
    template(base / "templates" / "web_nothreads_release.zip")
    (base / "Godot 4.4.1").mkdir()
    (base / "Godot 4.4.1" / "godot").write_text("")
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.4.1.stable.official.49a5bc7b6\n"))
    before = snapshot(tmp_path)
    rc, text = ib_demo.main(launcher_args(base)), capsys.readouterr().out
    assert rc == 0, text
    assert (
        snapshot(tmp_path) == before and not (base / "work area").exists()
    )  # nothing written, no work folder made
    assert (
        "[ok] lineage of every run: clip 999 gmr: pd" in text
        and "[ok] viewer patch (dry run, nothing written): applies exactly" in text
    )
    assert (
        "[ok] Godot" in text
        and "4.4.1.stable" in text
        and "single-threaded" in text
        and "FAIL" not in text
    )


def test_check_mode_lists_every_failure(tmp_path, monkeypatch, capsys):
    from evalkit.tools import ib_demo

    base = tmp_path / SPACES
    runs_folder(base / "runs")
    (base / "Interaction Bench").mkdir()
    template(base / "templates" / "web_nothreads_release.zip", shared=True)
    (base / "Godot 4.4.1").mkdir()
    (base / "Godot 4.4.1" / "godot").write_text("")
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.5.stable.official\n"))
    assert ib_demo.main(launcher_args(base)) == 1
    text = capsys.readouterr().out
    for w in (
        "[FAIL] InteractionBench viewer source",
        "[FAIL] Godot: ",
        "pinned to 4.4.1.stable",
        "[FAIL] web export template",
        "thread-enabled",
        "nothing was written",
    ):
        assert w in text, w
    assert not (base / "work area").exists()


@needs_web_extra
def test_godot_is_resolved_once_from_the_callers_folder_for_every_step(
    tmp_path, monkeypatch, capsys
):
    """The launcher started OUTSIDE the checkout with relative paths (spaces in all of them):
    --godot as a file, as a Godot.app bundle and as a
    command found through a relative PATH entry. The steps run in the repository, so each must get
    the absolute program the check ran."""
    from evalkit.tools import ib_demo

    base = tmp_path / SPACES
    runs_folder(base / "runs")
    viewer_from_patch(base / "Interaction Bench")
    template(base / "templates" / "web_nothreads_release.zip")
    exe = base / "Godot 4.4.1" / "godot"
    app = base / "Godot 4.4.1" / "Godot.app" / "Contents" / "MacOS" / "Godot"
    cmd = base / "bin dir" / ("godot441.exe" if os.name == "nt" else "godot441")
    for f in (exe, app, cmd):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
        f.chmod(0o755)
    monkeypatch.chdir(base)  # the caller's folder, not the checkout
    assert ROOT not in Path.cwd().resolve().parents and Path.cwd().resolve() != ROOT
    monkeypatch.setenv(
        "PATH", "bin dir" + os.pathsep + os.environ.get("PATH", "")
    )  # discovery may return a relative path
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.4.1.stable.official.49a5bc7b6\n"))
    steps = []
    monkeypatch.setattr(
        ib_demo,
        "step",
        lambda name, script, args, log, echo=print: steps.append((name, [str(x) for x in args])),
    )
    for i, (given, program) in enumerate(
        (("Godot 4.4.1/godot", exe), ("Godot 4.4.1/Godot.app", app), ("godot441", cmd))
    ):
        steps.clear()
        argv = launcher_args(
            Path("."), **{"--work": f"work {i}", "--godot": given}
        )  # every path relative to the caller
        assert ib_demo.main(["build", *argv[1:]]) == 0, capsys.readouterr().out
        viewer = dict(steps)["viewer"]
        godot = viewer[viewer.index("--godot") + 1]
        assert Path(godot).is_absolute() and os.path.samefile(godot, program), (given, godot)
        assert all(
            Path(viewer[viewer.index(k) + 1]).is_absolute()
            for k in ("--manifest", "--web-template", "--ib-repo", "--out")
        )
        monkeypatch.chdir(ROOT)  # where the child step runs
        assert os.path.samefile(GW.check_godot(godot)[0], program)
        monkeypatch.chdir(base)
    capsys.readouterr()
    assert (
        ib_demo.main(launcher_args(Path("."), **{"--godot": "no Godot here/godot"})) == 1
    )  # a clear error, nothing built
    text = capsys.readouterr().out
    assert (
        "[FAIL] Godot: Godot executable not found: no Godot here/godot "
        "(no such file or Godot.app bundle from"
        in text
        and "on PATH" in text
    )


def test_an_unsupported_outcome_schema_is_refused_before_anything_is_written(
    tmp_path, monkeypatch, capsys
):
    import sqlite3

    from evalkit.tools import ib_demo, ib_manifest

    base = tmp_path / SPACES
    mp = runs_folder(base / "runs")
    db = base / "runs" / "outcomes" / "gmr pd" / "run.sqlite3"
    con = sqlite3.connect(db)
    m = json.loads(con.execute("select manifest from run").fetchone()[0])
    m["schema"] = "interactionbench.outcome.sqlite.v2"
    con.execute("update run set manifest = ?", (json.dumps(m),))
    con.commit()
    con.close()
    with pytest.raises(
        SystemExit,
        match=r"clip 999 gmr: outcome .*schema is "
        r"'interactionbench.outcome.sqlite.v2'; this evaluator reads "
        r"'interactionbench.outcome.sqlite.v3' only",
    ):
        ib_manifest.verify(ib_manifest.load(mp))
    viewer_from_patch(base / "Interaction Bench")
    template(base / "templates" / "web_nothreads_release.zip")
    (base / "Godot 4.4.1").mkdir()
    (base / "Godot 4.4.1" / "godot").write_text("")
    monkeypatch.setattr(GW.subprocess, "run", fake_run("4.4.1.stable.official.49a5bc7b6\n"))
    before = snapshot(tmp_path)
    for mode in ("check", "build"):
        assert ib_demo.main([mode, *launcher_args(base)[1:]]) == 1
        text = capsys.readouterr().out
        assert (
            "[FAIL] lineage of every run: clip 999 gmr: outcome" in text
            and "sqlite.v2" in text
            and "nothing was written" in text
        )
    assert snapshot(tmp_path) == before and not (base / "work area").exists()


def test_viewer_replays_refuse_an_outcome_that_ended_early_and_keep_its_status(tmp_path):
    import numpy as np
    from test_ib_adapter import write_fixture
    from test_ib_physics import write_outcome

    from evalkit.tools import build_ib_viewer3d as V

    d = write_fixture(tmp_path)
    ref, idx, t_keep, fps, _ = V.kept_times(d / "reference.json")
    frames, status = V.outcome_frames(
        write_outcome(tmp_path / "term", d, status="terminated", fall_s=0.34),
        t_keep,
        fps,
        ["person1", "person2"],
        ["pelvis"],
    )
    assert status == "terminated" and len(frames) == len(idx) == 11 and frames[-1]["tick"] == 10
    assert np.isclose(frames[5]["actors"]["r1"]["body_poses"]["pelvis"][2], 0.9)
    with pytest.raises(SystemExit, match=r"covers frames 0..3 of 11.*whole clips only"):
        V.outcome_frames(
            write_outcome(tmp_path / "short", d, status="terminated", n_ticks=21),
            t_keep,
            fps,
            ["person1", "person2"],
            ["pelvis"],
        )


# ------------------------------------------------------------------------------------------------
# serve
def test_serve_refuses_a_folder_that_is_not_a_built_page(tmp_path):
    from evalkit.tools import ib_demo

    with pytest.raises(SystemExit, match="no index.html"):
        ib_demo.serve_site(tmp_path, 0)
    import evalkit.serve

    assert evalkit.serve.HOST == "127.0.0.1"
    with pytest.raises(SystemExit):
        ib_demo.main(
            ["serve", "--site", str(tmp_path), "--host", "0.0.0.0"]
        )  # there is no host option


def _can_bind_loopback():
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False


@pytest.mark.skipif(
    not _can_bind_loopback(), reason="this sandbox does not allow binding 127.0.0.1"
)
def test_a_built_page_is_served_on_loopback_without_godot_mujoco_or_interactionbench(tmp_path):
    site = tmp_path / SPACES / "page"
    (site / "viewer3d").mkdir(parents=True)
    (site / "index.html").write_text("<html>page</html>", encoding="utf-8")
    (site / "viewer3d" / "index.html").write_text("<html>viewer</html>", encoding="utf-8")
    code = (
        "import runpy, sys\n"
        # importing any of them now fails
        "for m in ('mujoco', 'trimesh', "
        "'scipy'): sys.modules[m] = None\n"
        f"sys.argv = ['ib_demo.py', 'serve', '--site', {str(site)!r}, '--port', '0']\n"
        "runpy.run_module('evalkit.tools.ib_demo', run_name='__main__', alter_sys=True)\n"
    )
    env = {**os.environ, "PYTHONUTF8": "1"}
    p = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(tmp_path),
    )
    try:
        port, seen, t0 = None, [], time.time()
        while port is None and time.time() - t0 < 30:
            line = p.stdout.readline()
            if not line:
                break
            seen.append(line)
            m = re.search(r"serving .* at http://127\.0\.0\.1:(\d+)/", line)
            port = int(m.group(1)) if m else None
        assert port, "".join(seen)
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/viewer3d/index.html", timeout=10
        ) as r:
            assert r.status == 200 and r.read() == b"<html>viewer</html>"
    finally:
        p.terminate()
        p.wait(timeout=10)


def test_ib_outcome_argument_with_commas_and_spaces_in_paths(tmp_path):
    from evalkit.cli import outcome_pair

    run = tmp_path / "outcomes, take 2" / "gmr pd"
    run.mkdir(parents=True)
    model = tmp_path / "models, g1" / "g1.xml"
    model.parent.mkdir()
    model.write_text("<mujoco/>")
    assert outcome_pair(f"{run},{model}") == (str(run), str(model))
    assert outcome_pair("a,b") == ("a", "b")
    with pytest.raises(SystemExit, match="RUN_DIR,MODEL.xml"):
        outcome_pair("no-comma")


def test_export_web_runs_godot_with_argument_lists_and_checks_the_output(tmp_path, monkeypatch):
    project, out, tpl = (
        tmp_path / SPACES / "project",
        tmp_path / SPACES / "out",
        tmp_path / SPACES / "web_nothreads_release.zip",
    )
    project.mkdir(parents=True)
    out.mkdir()
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        if "--export-release" in cmd:
            for n in GW.EXPORT_FILES:
                (out / n).write_text("x")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(GW.subprocess, "run", fake)
    GW.export_web("godot", project, out, tpl)
    assert calls[0] == ["godot", "--headless", "--path", str(project), "--import"]
    assert calls[1] == [
        "godot",
        "--headless",
        "--path",
        str(project),
        "--export-release",
        "Web",
        (out / "index.html").resolve().as_posix(),
    ]
    preset = (project / "export_presets.cfg").read_text(encoding="utf-8")
    assert (
        f'custom_template/release="{tpl.resolve().as_posix()}"' in preset
        and "variant/thread_support=false" in preset
    )
    for n in GW.EXPORT_FILES:
        (out / n).unlink()
    monkeypatch.setattr(
        GW.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "ERROR: Cannot export project", ""),
    )
    with pytest.raises(GW.GodotError, match="lacks index.html"):
        GW.export_web("godot", project, out, tpl)
    monkeypatch.setattr(
        GW.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "template not found"),
    )
    with pytest.raises(GW.GodotError, match=r"(?s)--import failed .*template not found"):
        GW.export_web("godot", project, out, tpl)


STAND_IN_GODOT = """# a stand-in for Godot 4.4.1: prints the version, and on --export-release writes the four output files and keeps a copy of the project for the test
import shutil, sys
from pathlib import Path
args = sys.argv[1:]
with open({log!r}, "a", encoding="utf-8") as f:
    f.write(repr(args) + "\\n")
if args == ["--version"]:
    print("4.4.1.stable.official.49a5bc7b6")
elif "--export-release" in args:
    out = Path(args[-1]).parent
    for n in ("index.html", "index.js", "index.wasm", "index.pck"):
        (out / n).write_text("stand-in")
    shutil.copytree(args[args.index("--path") + 1], {seen!r})
"""  # noqa: E501 (embedded fixture source kept verbatim)


def stand_in_launcher(folder: Path, code: str) -> Path:
    """An executable `godot` that runs `code` with this Python: a POSIX shell script, or a .cmd
    file on Windows. Paths may contain spaces."""
    script = folder / "stand_in_godot.py"
    script.write_text(code, encoding="utf-8")
    if os.name == "nt":
        launcher = folder / "godot.cmd"
        # Percent signs in a literal batch-file path are positional-argument escapes
        # even inside quotes (the public test path deliberately includes "%20").
        python_path, script_path = (str(p).replace("%", "%%") for p in (sys.executable, script))
        launcher.write_text(
            f'@"{python_path}" "{script_path}" %*\r\n', encoding="utf-8", newline=""
        )
    else:
        launcher = folder / "godot"
        launcher.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
        )
        launcher.chmod(0o755)
    return launcher


def test_the_viewer_build_glue_with_a_stand_in_godot(tmp_path):
    import ast

    from test_adapters import MINI_XML

    from evalkit.tools import build_ib_viewer3d as V

    base = tmp_path / SPACES
    mesh_xml = MINI_XML.replace(
        '<mujoco model="mini">',
        '<mujoco model="mini"><asset><mesh name="m" vertex="0 0 0 0.1 0 '
        '0 0 0.1 0 0 0 0.1"/></asset>',
        1,
    ).replace(
        "<freejoint/>",
        '<freejoint/><geom type="mesh" mesh="m" group="2" contype="0" conaffinity="0"/>',
        1,
    )
    mp = runs_folder(base / "runs", xml=mesh_xml)
    ib = base / "Interaction Bench"
    src = viewer_from_patch(ib)
    before = src.read_bytes()
    tpl = template(base / "templates" / "web_nothreads_release.zip")
    log, seen = base / "godot.log", base / "project seen by godot"
    (base / "Godot 4.4.1").mkdir()
    godot = stand_in_launcher(
        base / "Godot 4.4.1", STAND_IN_GODOT.format(log=str(log), seen=str(seen))
    )
    out = base / "viewer out"
    assert (
        V.main(
            [
                "--manifest",
                str(mp),
                "--godot",
                str(godot),
                "--web-template",
                str(tpl),
                "--ib-repo",
                str(ib),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert src.read_bytes() == before  # the checkout is never written
    assert sorted(p.name for p in out.iterdir()) == [
        "LICENSE-InteractionBench",
        "index.html",
        "index.js",
        "index.pck",
        "index.wasm",
        "viewer3d.json",
    ]
    meta = json.loads((out / "viewer3d.json").read_text(encoding="utf-8"))
    assert (
        meta["replays"]
        == {"999": {"ib_gmr": {"kinematic": "999_ib_gmr_kinematic", "pd": "999_ib_gmr_pd"}}}
        and meta["runs"]["999"]["n_frames"] == 11
    )
    assert meta["status"] == {"999_ib_gmr_kinematic": "completed", "999_ib_gmr_pd": "completed"}
    replay = json.loads((seen / "999_ib_gmr_pd.json").read_text(encoding="utf-8"))
    assert (
        replay["execution_status"] == "completed"
        and len(replay["frames"]) == 11
        and set(replay["frames"][0]["actors"]["r1"]["body_poses"]) == {"pelvis"}
    )
    assert (
        "start_frame := -1" in (seen / "viewer.gd").read_text(encoding="utf-8")
        and (seen / "g1.bin").stat().st_size > 0
    )
    preset = (seen / "export_presets.cfg").read_text(encoding="utf-8")
    assert f'custom_template/release="{tpl.resolve().as_posix()}"' in preset
    calls = [ast.literal_eval(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert (
        calls[0] == ["--version"]
        and calls[-2][:2] == ["--headless", "--path"]
        and calls[-2][-1] == "--import"
    )
    assert calls[-1][-3:] == ["--export-release", "Web", (out / "index.html").resolve().as_posix()]
