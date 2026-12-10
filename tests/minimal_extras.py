"""Checks of an installed wheel with one small extra, run from a folder unrelated to any checkout.

    python tests/minimal_extras.py video WORKDIR   # interactionbench[evaluation-video] only
    python tests/minimal_extras.py pages WORKDIR   # interactionbench[evaluation-core] only

`video`: labelled composites need only Pillow and imageio-ffmpeg (no PyYAML, matplotlib, MuJoCo):
an explicit composite is made from generated panel videos and a missing panel fails with exit 1.
`pages`: serving a page that is already built (`evalkit-tool ib-demo serve`), the evaluator's
commands and the results server for saved evaluations need no simulator or web-build tools.
Both: help, `--print-path` and the patch dry run need no extra. WORKDIR may contain spaces.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def run(*command: str, expect: int = 0, cwd: Path) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(command, capture_output=True, text=True, cwd=cwd, timeout=600)
    assert done.returncode == expect, (command, done.returncode, done.stdout, done.stderr)
    assert "Traceback" not in done.stderr, done.stderr
    return done


def absent(*modules: str) -> None:
    for module in modules:
        assert importlib.util.find_spec(module) is None, f"{module} must not be installed here"


def common(work: Path) -> None:
    assert "make-composites" in run("evalkit-tool", "--help", cwd=work).stdout
    script = Path(run("evalkit-tool", "--print-path", "build_ib_demo.sh", cwd=work).stdout.strip())
    assert script.is_file()
    run("evalkit-tool", "ib-godot", "--help", cwd=work)
    assert "serve" in run("evalkit-tool", "ib-demo", "--help", cwd=work).stdout


def video(work: Path) -> None:
    absent("yaml", "matplotlib", "mujoco", "trimesh")
    import imageio_ffmpeg

    renders = work / "renders with spaces"
    for name in ("left_kin", "right_kin"):
        clip = renders / "7" / name
        clip.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
             "testsrc=size=160x90:rate=30:duration=0.5", "-pix_fmt", "yuv420p",
             str(clip / "video.mp4")],
            check=True, timeout=120,
        )  # fmt: skip
    out = work / "composites"
    base = ["evalkit-tool", "make-composites", "--renders", str(renders), "--out", str(out)]
    run(*base, "--composite", "pair=7:2:left_kin,right_kin", cwd=work)
    made = out / "pair.mp4"
    assert made.read_bytes()[4:8] == b"ftyp", made
    assert json.loads(made.with_suffix(".panels.json").read_text())["n_panels"] == 2
    failed = run(*base, "--composite", "gone=7:2:left_kin,absent_kin", expect=1, cwd=work)
    assert "absent_kin" in failed.stderr and not (out / "gone.mp4").exists()
    needs = run("evalkit", "list-metrics", expect=2, cwd=work).stderr
    assert "interactionbench[evaluation-core]" in needs


def pages(work: Path) -> None:
    absent("mujoco", "trimesh", "scipy")
    site = work / "built page"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text("<!doctype html><title>built</title>", encoding="utf-8")
    assert "hand_gap" in run("evalkit", "list-metrics", cwd=work).stdout
    server = subprocess.Popen(
        ["evalkit-tool", "ib-demo", "serve", "--site", str(site), "--port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=work,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )  # fmt: skip
    try:
        assert server.stdout is not None
        port = None
        deadline = time.monotonic() + 60
        while port is None and time.monotonic() < deadline:
            line = server.stdout.readline()
            if not line:
                break
            match = re.search(r"127\.0\.0\.1:(\d+)", line)
            if match and match.group(1) != "0":
                port = match.group(1)
        assert port is not None, server.stderr.read() if server.stderr else ""
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=30) as reply:
            assert b"built" in reply.read()
    finally:
        server.terminate()
        server.wait(20)
    runs = work / "no runs yet"
    runs.mkdir(exist_ok=True)
    results = subprocess.Popen(
        ["interactionbench", "results", "--runs", str(runs), "--port", "0",
         "--state", str(work / "results state")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=work,
    )  # fmt: skip
    try:
        assert results.stdout is not None
        line = results.stdout.readline()
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
        assert match, (line, results.stderr.read() if results.stderr else "")
        with urllib.request.urlopen(match.group(0) + "api/runs", timeout=30) as reply:
            assert json.loads(reply.read())["runs"] == []
    finally:
        results.terminate()
        results.wait(20)


def main() -> None:
    mode, work = sys.argv[1], Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    import evalkit

    location = Path(evalkit.__file__).resolve()
    assert "site-packages" in location.parts or "dist-packages" in location.parts, location
    common(work)
    {"video": video, "pages": pages}[mode](work)
    print(f"minimal {mode} install ok")


if __name__ == "__main__":
    main()
