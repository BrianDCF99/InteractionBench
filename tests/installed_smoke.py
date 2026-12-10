"""End-to-end check of an installed wheel, run from a folder unrelated to any checkout.

    python tests/installed_smoke.py WORKDIR

Uses only the installed console scripts and packages (the synthetic trial inputs come from
`evaluation_fixtures.py` beside this file): a trial with `run --evaluate`, a reused `evaluate`,
the evaluator's commands and tools, the launcher's check-only mode, and the results server with
its pages and endpoints. WORKDIR may contain spaces; nothing is written elsewhere except the
per-user cache folder.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from evaluation_fixtures import write_trial


def run(*command: str, expect: int = 0, cwd: Path) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(command, capture_output=True, text=True, cwd=cwd, timeout=900)
    assert done.returncode == expect, (command, done.returncode, done.stdout, done.stderr)
    return done


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    import evalkit
    import interactionbench

    for package in (evalkit, interactionbench):
        location = Path(package.__file__).resolve()
        assert "site-packages" in location.parts or "dist-packages" in location.parts, location
    paths = write_trial(work / "trial with spaces")
    outcome_line = run(
        "interactionbench", "run", str(paths["setup"]), "--run-id", "smoke", "--evaluate",
        "--evaluation-config", str(paths["config"]), cwd=work,
    ).stdout  # fmt: skip
    printed = json.loads(outcome_line)
    assert printed["result"]["status"] == "completed", printed
    assert printed["evaluation"]["status"] == "completed", printed
    again = json.loads(
        run("interactionbench", "evaluate", printed["outcome"], "--config", str(paths["config"]),
            cwd=work).stdout
    )  # fmt: skip
    assert (
        again["reused"] is True and again["evaluation_id"] == printed["evaluation"]["evaluation_id"]
    )
    assert "report.txt" in again["outputs"] and "gap_curves.json" in again["outputs"]
    assert "hand_gap" in run("evalkit", "list-metrics", cwd=work).stdout
    assert (
        "hand_gap"
        in run("interactionbench", "metrics", "cite", "--metrics", "hand_gap", cwd=work).stdout
    )
    assert "plot-metrics" in run("evalkit-tool", "--help", cwd=work).stdout
    script = Path(run("evalkit-tool", "--print-path", "build_ib_demo.sh", cwd=work).stdout.strip())
    assert script.is_file()
    run(
        "evalkit-tool", "ib-demo", "check", "--manifest", "missing dir/manifest.json",
        "--work", "work dir", "--ib-repo", "no ib", "--godot", "no godot",
        "--web-template", "none.zip", expect=1, cwd=work,
    )  # fmt: skip
    assert not (work / "work dir").exists()
    serve_results(work, paths)
    print("installed smoke ok")


def serve_results(work: Path, paths: dict[str, Path]) -> None:
    server = subprocess.Popen(
        ["interactionbench", "results", "--runs", str(paths["runs"]), "--port", "0",
         "--state", str(work / "server state"), "--evaluation-config", str(paths["config"])],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=work,
    )  # fmt: skip
    try:
        assert server.stdout is not None
        line = server.stdout.readline()
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
        assert match, line
        base = f"http://127.0.0.1:{match.group(1)}"

        def get(path: str) -> bytes:
            with urllib.request.urlopen(base + path, timeout=120) as response:
                return bytes(response.read())

        runs = json.loads(get("/api/runs"))["runs"]
        assert [r["summary"]["classification"] for r in runs] == ["completed"]
        evaluation = runs[0]["evaluations"][0]
        assert evaluation["status"] == "completed"
        name = evaluation["name"]
        assert b"demo.js" in get(f"/sets/{name}/")
        assert b"window.EM_DEMO" in get(f"/sets/{name}/demo.js")
        assert json.loads(get(f"/api/runs/{runs[0]['run']}/replay.json"))["frames"]
        assert b"Interaction evaluation viewer" in get(f"/sets/{name}/site/")
        files = f"/api/runs/{runs[0]['run']}/evaluations/{evaluation['evaluation_key']}/files/"
        assert b"SELECTED METRICS" in get(files + "report.txt")
        request = urllib.request.Request(
            base + "/api/evaluate",
            data=json.dumps({"run": runs[0]["run"], "config": name}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            job = json.loads(response.read())
        deadline = time.monotonic() + 300
        while json.loads(get(f"/api/jobs/{job['job']}"))["status"] in ("queued", "running"):
            assert time.monotonic() < deadline
            time.sleep(0.2)
        assert json.loads(get(f"/api/jobs/{job['job']}"))["result"]["reused"] is True
        # The Rules tab's Apply: the clip's evaluation computed again, with its physics run read
        # again from the Outcome, by the installed package's own child process.
        import yaml

        from evalkit.resources import SCENARIOS_DIR

        scenario = yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text(encoding="utf-8"))
        scenario["trigger"]["tau_m"] = 0.3
        clip = evaluation["clip"]
        request = urllib.request.Request(
            base + f"/sets/{name}/api/apply",
            data=json.dumps({"clip": clip, "scenario": scenario}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            applied = json.loads(response.read())
        (column,) = applied["physics"]
        assert len(applied["physics"][column]) == 1 and applied["curves"]["status"] == "available"
        table = next(t for t in applied["data"]["tables"] if t["clip_id"] == clip)
        assert table["trigger"]["tau_m"] == 0.3 and table["curves"]["candidates"]
        assert (work / "server state" / applied["folder"] / "physics.json").is_file()
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
    assert os.listdir(paths["runs"]) == ["smoke"]


if __name__ == "__main__":
    main()
