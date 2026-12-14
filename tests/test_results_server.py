"""`interactionbench results`: the catalogue, the evaluator's pages and the bounded JSON endpoints,
over real HTTP on a free local port. Every trial here is a real (synthetic) MuJoCo trial."""

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("yaml")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")

from evaluation_fixtures import write_trial  # noqa: E402

from interactionbench.evaluation import evaluate  # noqa: E402
from interactionbench.evaluation.catalog import Catalog  # noqa: E402
from interactionbench.evaluation.server import ResultsApp, make_server  # noqa: E402
from interactionbench.execution import run_attempt  # noqa: E402
from interactionbench.outcomes import ATTEMPT_FILE, OUTCOME_FILE, reserve_outcome  # noqa: E402

SET = "handshake-mini"


def _failing(monkeypatch: pytest.MonkeyPatch, after: int) -> None:
    from interactionbench import plugins

    real = plugins.controller_factory

    def factory(plugin: Any) -> Any:
        make = real(plugin)

        def create(context: Any, settings: Any) -> Any:
            controller = make(context, settings)
            calls = [0]

            def step(observation: Any) -> Any:
                calls[0] += 1
                if calls[0] > after:
                    raise RuntimeError(f"the controller broke in {Path.home() / 'secret'}")
                return controller.step(observation)

            return SimpleNamespace(
                period_ticks=controller.period_ticks,
                reset=controller.reset,
                step=step,
                provenance=controller.provenance,
            )

        return create

    monkeypatch.setattr("interactionbench.environment.controller_factory", factory)


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Two run folders with spaces: two completed PD trials that both recorded run ID `pd`
    (different gains, different folders), a shorter trial, a failed trial, an unfinished
    attempt; the completed ones evaluated."""
    base = tmp_path_factory.mktemp("results") / "study with spaces"
    paths = write_trial(base / "trial")
    setup = json.loads(paths["setup"].read_text())
    first, _ = run_attempt(paths["setup"], "pd")
    other = paths["setup"].with_name("setup-other.json")
    other.write_text(
        json.dumps(
            {
                **setup,
                "runs": "other runs",
                "controller": {"name": "pd", "settings": {"kp": 90, "kd": 5, "period_ticks": 1}},
            }
        )
    )
    second, _ = run_attempt(other, "pd")
    short = paths["setup"].with_name("setup-short.json")
    short.write_text(json.dumps({**setup, "simulation": {**setup["simulation"], "ticks": 120}}))
    shorter, _ = run_attempt(short, "short")
    with pytest.MonkeyPatch.context() as patch:
        _failing(patch, after=20)
        failed, failed_result = run_attempt(paths["setup"], "broken")
    assert failed_result["status"] == "failed"
    pending = reserve_outcome(paths["runs"], "pending", paths["setup"])
    for outcome in (first, second, shorter):
        result = evaluate(outcome, paths["config"])
        assert result.status == "completed", result.reason
    roots = [paths["runs"], second.parent]
    return {
        **paths,
        "first": first,
        "second": second,
        "short": shorter,
        "failed": failed,
        "pending": pending,
        "roots": roots,
    }


class Client:
    def __init__(self, app: ResultsApp):
        self.app = app
        self.server = make_server(app, 0)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def get(self, path: str, headers: dict[str, str] | None = None) -> tuple[int, str, bytes]:
        request = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.headers.get("Content-Type"), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type"), error.read()

    def json(self, path: str) -> Any:
        status, _, body = self.get(path)
        assert status == 200, body
        return json.loads(body)

    def post(
        self, path: str, body: Any, origin: str | None = "", content_type: str = "application/json"
    ) -> tuple[int, Any]:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        headers = {"Content-Type": content_type}
        if origin is not None:
            headers["Origin"] = origin or self.base
        request = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=200) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.app.close()


@pytest.fixture
def client(tree: dict[str, Any], tmp_path: Path) -> Any:
    app = ResultsApp(
        tree["roots"],
        state=tmp_path / "state with spaces",
        evaluation_configs=[tree["config"]],
        web_viewer=None,
    )
    served = Client(app)
    yield served
    served.close()


def _run(client: Client, folder: Path) -> dict[str, Any]:
    runs = client.json("/api/runs")["runs"]
    return next(r for r in runs if folder.as_posix().endswith(r["folder"]))


# ---- catalogue -------------------------------------------------------------------------------


def test_catalogue_lists_every_outcome_with_honest_states(client: Client, tree: dict[str, Any]):
    listing = client.json("/api/runs")
    by_folder = {r["folder"]: r for r in listing["runs"]}
    assert set(by_folder) == {"pd", "short", "broken", "pending"} or len(by_folder) == 5
    states = sorted(
        (r["summary"]["run_id"], r["summary"]["classification"]) for r in listing["runs"]
    )
    assert states == [
        ("broken", "failed"),
        ("pd", "completed"),
        ("pd", "completed"),
        ("pending", "unfinished"),
        ("short", "completed"),
    ]
    keys = {r["run"] for r in listing["runs"]}
    assert len(keys) == 5  # the two `pd` outcomes never collapse into one entry
    pending = next(r for r in listing["runs"] if r["summary"]["run_id"] == "pending")
    assert pending["replay"]["status"] == "unavailable" and pending["evaluations"] == []
    broken = next(r for r in listing["runs"] if r["summary"]["run_id"] == "broken")
    assert broken["summary"]["failure_phase"] == "controller"
    # the failure reason named a home folder: the browser never sees it
    text = json.dumps(listing)
    assert str(Path.home()) not in text and str(tree["first"]) not in text
    assert "…/secret" in broken["summary"]["reason"]
    completed = [r for r in listing["runs"] if r["summary"]["classification"] == "completed"]
    assert all(r["evaluations"][0]["status"] == "completed" for r in completed)
    short = next(r for r in completed if r["summary"]["run_id"] == "short")
    coverage = short["evaluations"][0]["physics"]["coverage"]
    assert coverage["complete"] is False and coverage["frames_observed"] < coverage["frames_total"]
    assert listing["configs"] == [SET] and listing["web_viewer"]["available"] is False


def test_catalogue_ids_are_stable_and_independent_of_root_order(tree: dict[str, Any], tmp_path):
    one = Catalog(tree["roots"])
    two = Catalog(list(reversed(tree["roots"])))
    assert {e.run_key for e in one.entries()} == {e.run_key for e in two.entries()}
    with pytest.raises(Exception, match="overlap"):
        Catalog([tree["roots"][0], tree["roots"][0] / "pd"])
    with pytest.raises(Exception, match="listed twice"):
        Catalog([tree["roots"][0], tree["roots"][0]])


def test_new_runs_appear_and_deep_folders_are_reported_not_dropped(tree: dict[str, Any], tmp_path):
    root = tmp_path / "nested runs"
    deep = root / "study" / "session" / "controller" / "runs"
    deep.mkdir(parents=True)
    catalog = Catalog([root], max_depth=8)
    assert catalog.entries() == []
    shutil.copytree(tree["first"], deep / "pd")
    assert [e.relative for e in catalog.entries()] == ["study/session/controller/runs/pd"]
    shallow = Catalog([root], max_depth=2)
    assert shallow.entries() == []
    assert shallow.truncated == [{"root": "nested runs", "folder": "study/session"}]


def test_symlinked_folders_are_never_followed_or_read(tree: dict[str, Any], tmp_path):
    root = tmp_path / "links"
    root.mkdir()
    shutil.copytree(tree["first"], root / "real")
    (root / "linked").symlink_to(tree["second"], target_is_directory=True)
    catalog = Catalog([root])
    entries = catalog.entries()
    assert [e.relative for e in entries] == ["real"]
    # the folder is swapped for a link after the scan: it is not read again
    shutil.move(root / "real", tmp_path / "moved")
    (root / "real").symlink_to(tree["second"], target_is_directory=True)
    assert catalog.entry(entries[0].run_key) is None
    assert catalog.summary(entries[0])["classification"] == "unreadable"
    assert catalog.evaluations(entries[0]) == []


def test_an_output_removed_between_validation_and_hashing_is_isolated(
    tree: dict[str, Any], tmp_path, monkeypatch
):
    from interactionbench.evaluation import artifacts

    root = tmp_path / "hash race"
    removed = root / "removed"
    shutil.copytree(tree["first"], removed)
    shutil.copytree(tree["second"], root / "kept")
    digest = artifacts.file_digest
    raced = []

    def remove_before_read(path):
        # The containment/regular-file check already succeeded. The owner can
        # remove this output before the following open, on every platform.
        if path.is_relative_to(removed) and path.name == "report.json":
            path.unlink()
            raced.append(path)
        return digest(path)

    monkeypatch.setattr(artifacts, "file_digest", remove_before_read)
    app = ResultsApp([root], state=tmp_path / "state")
    try:
        rows = {row["folder"]: row for row in app.runs()["runs"]}
        assert len(raced) == 1
        assert rows["removed"]["evaluations"][0]["status"] == "invalid"
        assert "report.json" in rows["removed"]["evaluations"][0]["reason"]
        assert rows["kept"]["evaluations"][0]["status"] == "completed"
        # The cached missing-file diagnosis must remain safe on the next poll.
        assert len(app.runs()["runs"]) == 2
    finally:
        app.close()


def test_runs_vanishing_while_polled_do_not_break_the_list(tree: dict[str, Any], tmp_path):
    root = tmp_path / "churn"
    root.mkdir()
    for k in range(3):
        shutil.copytree(tree["first"], root / f"r{k}")
    app = ResultsApp([root], state=tmp_path / "state")
    errors: list[BaseException] = []

    def poll() -> None:
        for _ in range(20):
            try:
                app.runs()
            except BaseException as error:  # noqa: BLE001 - collected for the assertion
                errors.append(error)

    worker = threading.Thread(target=poll)
    worker.start()
    for k in range(3):
        shutil.rmtree(root / f"r{k}")
        time.sleep(0.01)
    worker.join(60)
    app.close()
    assert errors == []


def test_empty_root_and_missing_root(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    app = ResultsApp([tmp_path / "empty"], state=tmp_path / "state")
    try:
        assert app.runs()["runs"] == [] and app.sets() == []
    finally:
        app.close()
    with pytest.raises(Exception, match="does not exist"):
        ResultsApp([tmp_path / "absent"], state=tmp_path / "state2")
    with pytest.raises(Exception, match="must not be inside a run folder"):
        ResultsApp([tmp_path / "empty"], state=tmp_path / "empty" / "state")


# ---- run details, evaluation records and their files ------------------------------------------


def test_evaluation_records_and_files_are_served_by_listed_name_only(
    client: Client, tree: dict[str, Any]
):
    run = _run(client, tree["first"])
    evaluation = run["evaluations"][0]
    detail = client.json(f"/api/runs/{run['run']}/evaluations/{evaluation['evaluation_key']}")
    assert detail["status"] == "completed" and detail["valid"] is True
    assert detail["outcome"]["clip"] == evaluation["clip"]
    base = f"/api/runs/{run['run']}/evaluations/{evaluation['evaluation_key']}/files/"
    status, kind, body = client.get(base + "report.txt")
    assert status == 200 and kind.startswith("text/plain") and b"SELECTED METRICS" in body
    status, kind, body = client.get(base + "metrics_long.csv")
    assert status == 200 and kind.startswith("text/csv") and body.startswith(b"clip,")
    status, kind, body = client.get(base + "grouped_bars.png")
    assert status == 200 and kind == "image/png" and body[:4] == b"\x89PNG"
    for bad in ("evaluation.json", "../../run.sqlite3", "%2e%2e/%2e%2e/attempt.json", "nope.txt"):
        status, _, body = client.get(base + bad)
        assert status in (400, 404), bad
        assert b"Traceback" not in body and str(tree["first"]).encode() not in body
    status, _, _ = client.get(f"/api/runs/{run['run']}/evaluations/e{'0' * 24}")
    assert status == 404
    assert client.get("/api/runs/not-a-key")[0] == 404


def test_an_output_replaced_by_a_link_through_its_folder_is_never_served(
    tree: dict[str, Any], tmp_path: Path
):
    root = tmp_path / "escape"
    shutil.copytree(tree["first"], root / "pd")
    folder = next((root / "pd" / "evaluations").glob(f"{SET}-*"))
    secret = tmp_path / "outside"
    secret.mkdir()
    (secret / "report.txt").write_text("private")
    shutil.rmtree(folder / "inputs")
    (folder / "inputs").symlink_to(secret, target_is_directory=True)
    (secret / "robot.yaml").write_text("private")
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        run = served.json("/api/runs")["runs"][0]
        evaluation = run["evaluations"][0]
        assert evaluation["status"] == "invalid" and "inputs/robot.yaml" in evaluation["reason"]
        status, _, body = served.get(
            f"/api/runs/{run['run']}/evaluations/{evaluation['evaluation_key']}/files/"
            "inputs/robot.yaml"
        )
        assert status == 404 and b"private" not in body
    finally:
        served.close()


def test_replays_are_exported_once_into_the_state_folder(client: Client, tree: dict[str, Any]):
    run = _run(client, tree["first"])
    before = {p.name for p in tree["first"].iterdir()}
    results: list[tuple[int, str, bytes]] = []
    workers = [
        threading.Thread(
            target=lambda: results.append(client.get(f"/api/runs/{run['run']}/replay.json"))
        )
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert {status for status, _, _ in results} == {200}
    assert len({body for _, _, body in results}) == 1
    replay = json.loads(results[0][2])
    assert replay["schema"] == "interactionbench.replay.v1" and len(replay["frames"]) == 101
    assert {p.name for p in tree["first"].iterdir()} == before  # nothing written beside the run
    cache = client.app.state / "replays" / run["run"]
    assert (cache / "replay-receipt.json").is_file()
    pending = next(
        r for r in client.json("/api/runs")["runs"] if r["summary"]["run_id"] == "pending"
    )
    status, _, body = client.get(f"/api/runs/{pending['run']}/replay.json")
    assert status == 409 and b"no saved replay" in body


def test_serving_replays_and_pages_never_starts_an_evaluation(client: Client, tree: dict[str, Any]):
    def counts() -> list[int]:
        return [
            len(list((run / "evaluations").iterdir())) if (run / "evaluations").is_dir() else 0
            for run in (tree["first"], tree["second"], tree["short"])
        ]

    before = counts()
    run = _run(client, tree["first"])
    for _ in range(3):
        assert client.get(f"/api/runs/{run['run']}/replay.json")[0] == 200
        assert client.get(f"/sets/{SET}/demo.js")[0] == 200
        assert client.get("/api/runs")[0] == 200
    assert counts() == before
    assert client.json("/api/jobs") == []


# ---- security --------------------------------------------------------------------------------


def test_requests_must_name_this_server_and_mutations_must_come_from_it(client: Client):
    assert client.get("/api/runs", headers={"Host": "evil.example"})[0] == 403
    assert client.get("/api/runs", headers={"Host": f"localhost:{client.port}"})[0] == 200
    body = {"run": "r" + "0" * 24, "config": SET}
    assert client.post("/api/evaluate", body, origin="http://evil.example")[0] == 403
    assert client.post("/api/evaluate", body, origin=None)[0] == 403
    assert client.post("/api/evaluate", body, content_type="text/plain")[0] == 415
    assert client.post("/api/evaluate", b"x" * 20_000)[0] == 413
    assert client.post("/api/evaluate", b"{not json")[0] == 400
    status, answer = client.post("/api/evaluate", {"run": "r" + "0" * 24, "config": SET, "x": 1})
    assert status == 400 and "unknown fields" in answer["error"]
    assert client.post("/api/evaluate", body)[0] == 404  # an unknown run
    for path in ("/../etc/passwd", "/sets/x/../../y", "/api/runs/%2e%2e", "/sets/%00/"):
        status, _, payload = client.get(path)
        assert status in (400, 404) and b"Traceback" not in payload
    status, _, payload = client.get("/sets/not-a-set/")
    assert status == 404 and json.loads(payload)["error"].startswith("no completed evaluations")


# ---- background evaluation jobs ---------------------------------------------------------------


def test_evaluate_runs_in_the_background_once_per_identity(client: Client, tree: dict[str, Any]):
    run = _run(client, tree["second"])
    status, job = client.post("/api/evaluate", {"run": run["run"], "config": SET})
    assert status == 202 and job["status"] in ("queued", "running", "finished")
    again = client.post("/api/evaluate", {"run": run["run"], "config": SET})[1]
    assert again["job"] == job["job"] or again["status"] == "queued"
    deadline = time.monotonic() + 120
    while client.json(f"/api/jobs/{job['job']}")["status"] in ("queued", "running"):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    done = client.json(f"/api/jobs/{job['job']}")
    assert done["status"] == "finished" and done["result"]["status"] == "completed"
    assert done["result"]["reused"] is True  # the fixture evaluated it already
    assert "directory" not in done["result"]
    pending = next(
        r for r in client.json("/api/runs")["runs"] if r["summary"]["run_id"] == "pending"
    )
    job = client.post("/api/evaluate", {"run": pending["run"], "config": SET})[1]
    while client.json(f"/api/jobs/{job['job']}")["status"] in ("queued", "running"):
        time.sleep(0.05)
    refused = client.json(f"/api/jobs/{job['job']}")
    assert refused["status"] == "error" and "unfinished" in refused["error"]
    assert refused["diagnostic"] and str(tree["pending"]) not in json.dumps(refused)
    log = (client.app.state / "logs" / "server.log").read_text()
    assert refused["diagnostic"] in log
    assert client.post("/api/evaluate", {"run": run["run"], "config": "other"})[0] == 400


# ---- the evaluator's pages for an evaluation set ----------------------------------------------


def _demo(client: Client) -> dict[str, Any]:
    text = client.get(f"/sets/{SET}/demo.js")[2].decode()
    return json.loads(text.split("window.EM_DEMO = ", 1)[1].split(";\n", 1)[0])


def test_set_page_has_every_run_and_view_of_the_shared_clip(client: Client, tree: dict[str, Any]):
    sets = client.json("/api/sets")
    assert sets == [{"name": SET, "outcomes": 3, "clips": [sets[0]["clips"][0]]}]
    clip = sets[0]["clips"][0]
    assert clip.startswith("synthetic-")  # the import's source name and motion hash, not a run ID
    status, kind, html = client.get(f"/sets/{SET}/")
    assert status == 200 and b'src="demo.js"' in html and b"InteractionBench results" in html
    for name in ("js/00_schemas.js", "config.js", "data.js", "demo.js", "js/00_core.js",
                 "js/05_builder.js", "js/10_rules.js", "js/47_results_page.js",
                 "css/page.css"):  # fmt: skip
        status, _, body = client.get(f"/sets/{SET}/{name}")
        assert status == 200 and body, name
        assert str(tree["first"].parent).encode() not in body
    demo = _demo(client)
    assert demo["mode"] == "results" and demo["set"] == SET
    modes = [m for m in demo["viewer"]["modes"] if m != "kinematic"]
    assert len(modes) == 3  # pd (gains 120), pd (gains 90), short: one physics run each
    labels = [demo["viewer"]["mode_names"][m] for m in modes]
    assert sum("run pd (" in label for label in labels) == 2  # same run ID: told apart by folder
    frames = demo["frames"][clip]
    assert set(frames) == {"human", "ib_fixture"} and frames["human"]["n_frames"] == 31
    assert set(demo["overlay"][clip]) == {"human", "ib_fixture"}
    assert len(demo["overlay"][clip]["human"]["wrists"]) == 31
    assert demo["viewer"]["defaults"][0] == "human"
    # without a browser viewer build there are no 3D replays, and choices say why
    assert demo["viewer3d"]["replays"] == {}
    for mode in modes:
        assert "no 3D replay" in demo["choices"][clip]["ib_fixture"][mode]
    assert demo["choices"][clip]["ib_fixture"]["kinematic"] is None  # rendered frames exist
    physics = demo["physics"][clip]["ib_fixture"]
    assert set(physics) == set(modes)
    status, kind, jpeg = client.get(f"/sets/{SET}/frames/{clip}/human/0010.jpg")
    assert status == 200 and kind == "image/jpeg" and jpeg[:2] == b"\xff\xd8"
    assert client.get(f"/sets/{SET}/frames/{clip}/human/9999.jpg")[0] == 404
    assert client.get(f"/sets/{SET}/frames/{clip}/../0000.jpg")[0] in (400, 404)
    assert client.get(f"/sets/{SET}/viewer3d/index.html")[0] == 404
    data = client.get(f"/sets/{SET}/data.js")[2].decode()
    tables = json.loads(data.split("window.EM_DATA.data = ", 1)[1].split(";\nwindow", 1)[0])
    table = next(t for t in tables["tables"] if t["clip_id"] == clip)
    assert table["columns"] == ["ib_fixture"]
    assert set(table["curves"]["candidates"]) == {
        "ib_fixture",
        *(f"ib_fixture_physics_{m}" for m in modes),
    }
    short = next(m for m in modes if "short" in demo["viewer"]["mode_names"][m])
    curve = table["curves"]["candidates"][f"ib_fixture_physics_{short}"]
    assert curve["frames_observed"] < len(table["curves"]["candidates"]["ib_fixture"]["values"])


def _identity() -> dict[str, str]:
    """The identity of a browser viewer build made from this installation's viewer code."""
    from interactionbench.evaluation import web_runtime

    identity = {
        **web_runtime.installed_identity(),
        "template_sha256": "0" * 64,
        "godot": "4.4.1.stable.official",
    }
    return {**identity, "build_id": web_runtime.identity_digest(identity)}


def test_set_page_offers_3d_replays_with_a_viewer_build(tree: dict[str, Any], tmp_path: Path):
    from interactionbench.evaluation import web_runtime

    build = tmp_path / "viewer build"
    build.mkdir()
    files = {}
    for name in ("index.html", "index.js", "index.wasm", "index.pck"):
        (build / name).write_bytes(name.encode())
        files[name] = __import__("hashlib").sha256(name.encode()).hexdigest()
    (build / "runtime.json").write_text(
        json.dumps({"schema": web_runtime.SCHEMA, "identity": _identity(), "files": files})
    )
    app = ResultsApp(tree["roots"], state=tmp_path / "state", web_viewer=build)
    served = Client(app)
    try:
        demo = _demo(served)
        clip = next(iter(demo["frames"]))
        replays = demo["viewer3d"]["replays"][clip]["ib_fixture"]
        assert set(replays) == {
            "kinematic",
            *[m for m in demo["viewer"]["modes"] if m != "kinematic"],
        }
        for mode, name in replays.items():
            status, kind, body = served.get(f"/sets/{SET}/viewer3d/data/{name}.json")
            replay = json.loads(body)
            assert status == 200 and replay["schema"] == "interactionbench.replay.v1"
            assert len(replay["frames"]) == demo["viewer3d"]["frames"][name]
            # the synthetic model has no meshes: the viewer is told so without an error
            assert served.get(f"/sets/{SET}/viewer3d/data/{name}.glb")[0] == 204
            assert mode == "kinematic" or replay["execution_status"] == "completed"
        assert served.get(f"/sets/{SET}/viewer3d/data/k{'0' * 24}.json")[0] == 404
        # with 3D views, the page opens a physics run beside the human and the reference
        defaults = demo["viewer"]["defaults"]
        assert defaults[:2] == ["human", "ib_fixture:kinematic"] and len(defaults) == 3
        assert demo["choices"][clip]["ib_fixture"][defaults[2].split(":")[1]] is None
        status, kind, body = served.get(f"/sets/{SET}/viewer3d/index.wasm")
        assert status == 200 and kind == "application/wasm" and body == b"index.wasm"
        assert served.get(f"/sets/{SET}/viewer3d/runtime.json")[0] == 404
        (build / "index.js").write_text("tampered")
        assert served.get(f"/sets/{SET}/viewer3d/index.js")[0] == 503
    finally:
        served.close()


def _edit_record(folder: Path, edit: Any) -> None:
    path = folder / "evaluation.json"
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))


def test_references_sharing_a_prefix_and_look_alike_methods_keep_their_own_columns(
    tree: dict[str, Any], tmp_path: Path
):
    """Two references of one method whose SHA-256 share their first six hex digits, and a method
    whose name looks like a generated column: each stays its own column on the page, in the
    reports, the physics blocks, the choices and the static site (nothing is deduplicated away)."""
    root = tmp_path / "columns"
    a = "abcdef" + "0" * 58
    b = "abcdef" + "1" * 58
    for name in ("a", "b", "c"):
        shutil.copytree(tree["first"], root / name / "pd")
    results = {n: next((root / n / "pd" / "evaluations").glob(f"{SET}-*")) for n in "abc"}
    _edit_record(results["a"], lambda r: r["outcome"].update(reference_sha256=a))
    _edit_record(results["b"], lambda r: r["outcome"].update(reference_sha256=b))
    # a valid method name spelled like the column a six-digit prefix used to give
    look_alike = "ib_fixture_abcdef"

    def rename(record: dict[str, Any]) -> None:
        clip = record["outcome"]["clip"]
        old, new = f"common/{clip}_ib_fixture.npz", f"common/{clip}_{look_alike}.npz"
        (results["c"] / old).rename(results["c"] / new)
        record["outputs"][new] = record["outputs"].pop(old)
        record["outcome"].update(method=look_alike, reference_sha256="f" * 64)

    _edit_record(results["c"], rename)
    from interactionbench.evaluation.webui import _columns

    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        assert len(page.items) == 3
        columns = _columns(page.items)
        by_reference = {i.reference: columns[i.key] for i in page.items}
        assert len(set(columns.values())) == 3, columns
        assert by_reference[a] != by_reference[b]
        assert by_reference[a].startswith("ib_fixture~abcdef0")
        assert by_reference[b].startswith("ib_fixture~abcdef1")
        assert by_reference["f" * 64] == look_alike
        demo = _demo(served)
        clip = next(iter(demo["frames"]))
        assert sorted(demo["viewer"]["methods"]) == sorted(columns.values())
        names = demo["viewer"]["method_names"]
        assert names[by_reference[a]] == "FIXTURE (abcdef0)"
        assert names[by_reference[b]] == "FIXTURE (abcdef1)"
        assert len(set(names.values())) == 3
        for column in columns.values():
            assert demo["physics"][clip][column], column  # one physics run each
            assert demo["choices"][clip][column]["kinematic"] is None, column
        data = served.get(f"/sets/{SET}/data.js")[2].decode()
        tables = json.loads(data.split("window.EM_DATA.data = ", 1)[1].split(";\nwindow", 1)[0])
        assert sorted({r["variant"] for r in tables["reports"]}) == sorted(columns.values())
        table = next(t for t in tables["tables"] if t["clip_id"] == clip)
        assert sorted(table["columns"]) == sorted(columns.values())
        # (the look-alike's curves file still names its original method, so only the two
        # reference columns are checked here)
        assert {by_reference[a], by_reference[b]} <= set(table["curves"]["candidates"])
        sources = app._clip_npz(page, clip)
        assert sorted(c for c, _, _ in sources) == sorted(columns.values())
        manifest = json.loads(served.get(f"/sets/{SET}/site/manifest.json")[2])
        runs = {r["id"].split("/")[0] for r in manifest["clips"][clip]["runs"]}
        assert runs == set(columns.values())
        status, _, jpeg = served.get(f"/sets/{SET}/frames/{clip}/{by_reference[b]}/0003.jpg")
        assert status == 200 and jpeg[:2] == b"\xff\xd8"
    finally:
        served.close()


def test_column_ids_stay_distinct_whatever_a_method_is_called():
    """The uniqueness pass of the column IDs, also for method names a record could only carry if
    it bypassed validation: prefixes grow to the full reference, then IDs are numbered."""
    from interactionbench.evaluation.webui import _column_names, _columns

    a, b = "abcdef" + "0" * 58, "abcdef" + "0" * 57 + "1"

    def item(key: str, method: str, reference: str, clip: str = "c") -> Any:
        return SimpleNamespace(key=key, clip=clip, method=method, reference=reference, results={})

    items = [
        item("e1", "m", a),
        item("e2", "m", b),
        item("e3", f"m~{a}", "f" * 64),  # spelled exactly like the full-length column of `a`
        item("e4", "m", "9" * 64, clip="other"),  # one reference on its clip: the plain method
        item("e5", "m~abcdef", "e" * 64),
    ]
    columns = _columns(items)  # type: ignore[arg-type]
    assert len(set(columns.values())) == len(items), columns
    assert columns["e1"].startswith("m~abcdef0") and columns["e2"].startswith("m~abcdef0")
    assert columns["e4"] == "m"
    assert _columns(items) == columns  # deterministic
    labels = _column_names(items, columns)  # type: ignore[arg-type]
    assert len(set(labels.values())) == len(set(columns.values()))


def test_validation_timeout_logs_the_worker_location_without_exposing_it(client, monkeypatch):
    from interactionbench.evaluation import server

    release = threading.Event()

    def waiting_validation(name, payload):
        release.wait()
        return {}

    monkeypatch.setattr(client.app, "validate", waiting_validation)
    monkeypatch.setattr(server, "VALIDATE_TIMEOUT_S", 0.01)
    try:
        status, body = client.post(f"/sets/{SET}/api/validate", {"clip": "synthetic-handshake"})
        assert status == 504
        assert body == {"error": "took longer than 0.01 s"}
        diagnostic = (client.app.state / "logs/server.log").read_text(encoding="utf-8")
        assert "worker stack" in diagnostic
        assert "waiting_validation" in diagnostic
        assert "waiting_validation" not in json.dumps(body)
        assert str(client.app.state) not in json.dumps(body)
    finally:
        release.set()


def test_scenario_validate_and_apply_use_the_set_clips(client: Client, tree: dict[str, Any]):
    clip = client.json("/api/sets")[0]["clips"][0]
    choices = {
        "name": "applied_rule",
        "interaction": "handshake",
        "contact_pair": "right_wrist_to_right_wrist",
        "trigger_cm": 35.0,
        "trigger_min_frames": 3,
        "success": {"cm": 12, "min_frames": 3},
    }
    status, check = client.post(f"/sets/{SET}/api/validate", {"clip": clip, "choices": choices})
    if status != 200:
        # Hosted-only stalls need the blocked worker's actual location. This
        # synthetic test's local diagnostic is emitted only on failure.
        print((client.app.state / "logs/server.log").read_text(encoding="utf-8"))
    assert status == 200 and check["scope"].startswith("human reference only")
    assert check["windows"] and check["success"]["dist_m"] == 0.12
    status, applied = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "choices": choices})
    assert status == 200, applied
    table = next(t for t in applied["data"]["tables"] if t["clip_id"] == clip)
    assert table["columns"] == ["ib_fixture"]
    assert table["trigger"]["success"]["dist_m"] == 0.12
    folder = client.app.state / applied["folder"]
    assert (folder / "report.json").is_file() and (folder / "scenario.yaml").is_file()
    assert str(client.app.state) not in json.dumps(applied)
    bad = {**choices, "success": {"cm": -3, "min_frames": 3}}
    status, error = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "choices": bad})
    assert status == 400 and error["error"]
    assert client.post(f"/sets/{SET}/api/apply", {"clip": "../x", "choices": choices})[0] == 400
    assert client.post(f"/sets/{SET}/api/apply", {"clip": "other", "choices": choices})[0] == 400


def _page_data(client: Client) -> dict[str, Any]:
    data = client.get(f"/sets/{SET}/data.js")[2].decode()
    return json.loads(data.split("window.EM_DATA.data = ", 1)[1].split(";\nwindow", 1)[0])


def _handshake() -> dict[str, Any]:
    import yaml

    from evalkit.resources import SCENARIOS_DIR

    return yaml.safe_load((SCENARIOS_DIR / "handshake.yaml").read_text())


def _cells(table: dict[str, Any]) -> list[Any]:
    return [
        (row["key"], [c.get("value") for c in row["cells"]])
        for group in table["groups"]
        for row in group["rows"]
    ]


def test_rules_apply_recomputes_every_run_of_the_clip(client: Client, tree: dict[str, Any]):
    """Apply with the Rules tab's scenario document: with the scenario the clip was evaluated
    with, every number comes out as stored (kinematic table, per-run windows, each physics run's
    block, per-frame curves); with a changed trigger and hold, the windows, the hand-gap curves
    and each run's physics interaction numbers are computed again, the fall (which does not
    depend on the scenario) stays, and every run keeps its identity."""
    clip = client.json("/api/sets")[0]["clips"][0]
    demo = _demo(client)
    stored = demo["physics"][clip]["ib_fixture"]
    modes = set(stored)
    assert len(modes) == 3
    table = next(t for t in _page_data(client)["tables"] if t["clip_id"] == clip)
    status, same = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": _handshake()})
    assert status == 200, same
    assert set(same["physics"]["ib_fixture"]) == modes
    assert {(r["column"], r["mode"]) for r in same["runs"] if r["physics"]} == {
        ("ib_fixture", m) for m in modes
    }
    for mode in modes:
        assert same["physics"]["ib_fixture"][mode] == stored[mode], mode
    again = next(t for t in same["data"]["tables"] if t["clip_id"] == clip)
    assert _cells(again) == _cells(table)
    assert again["run_frames"] == table["run_frames"] and again["trigger"] == table["trigger"]
    assert same["curves"]["status"] == "available"
    for key, curve in table["curves"]["candidates"].items():
        assert again["curves"]["candidates"][key]["values"] == curve["values"], key
    # a changed trigger and hold: everything that depends on the window is computed again
    edited = _handshake()
    edited["trigger"] = {**edited["trigger"], "tau_m": 0.28, "k_frames": 3}
    edited["success"] = {"type": "distance_duration", "dist_m": 0.25, "min_frames": 4,
                         "pairs": "any", "agents": "any"}  # fmt: skip
    status, applied = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": edited})
    assert status == 200, applied
    new = next(t for t in applied["data"]["tables"] if t["clip_id"] == clip)
    assert new["trigger"]["tau_m"] == 0.28 and new["trigger"]["k_frames"] == 3
    assert new["trigger"]["success"]["dist_m"] == 0.25
    assert new["run_frames"]["ib_fixture"]["window"] != table["run_frames"]["ib_fixture"]["window"]
    assert new["curves"]["candidates"]["ib_fixture"]["windows"] == [
        new["run_frames"]["ib_fixture"]["window"]
    ]
    blocks = applied["physics"]["ib_fixture"]
    assert set(blocks) == modes
    for mode in modes:
        before, after = stored[mode], blocks[mode]
        assert after["source"]["run_id"] == before["source"]["run_id"]
        assert after["source"]["database_sha256"] == before["source"]["database_sha256"]
        assert after["fall"] == before["fall"]  # the fall does not depend on the scenario
        assert after["interaction"] != before["interaction"], mode
        curve = new["curves"]["candidates"][f"ib_fixture_physics_{mode}"]
        assert curve["windows"] == new["curves"]["candidates"]["ib_fixture"]["windows"]
    records = applied["reports"]
    assert {r["variant"] for r in records} == {"ib_fixture"}
    assert all(r["result"]["scenario"]["tau_m"] == 0.28 for r in records)
    folder = client.app.state / applied["folder"]
    for name in ("report.json", "physics.json", "curves.json", "scenario.yaml"):
        assert (folder / name).is_file(), name
    assert "0.28" in (folder / "scenario.yaml").read_text()
    assert str(client.app.state) not in json.dumps(applied)
    assert str(tree["first"].parent) not in json.dumps(applied)
    # a scenario the evaluator's loader refuses is a 400, and nothing is written
    folders = set((client.app.state / "applied" / SET).iterdir())
    bad = {**edited, "trigger": {**edited["trigger"], "tau_m": -1}}
    status, error = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": bad})
    assert status == 400 and "tau_m" in error["error"]
    status, error = client.post(
        f"/sets/{SET}/api/apply", {"clip": clip, "scenario": {**edited, "shares": 80}}
    )
    assert status == 400 and "unknown scenario keys" in error["error"]
    both = {"clip": clip, "scenario": edited, "choices": {}}
    assert client.post(f"/sets/{SET}/api/apply", both)[0] == 400
    assert set((client.app.state / "applied" / SET).iterdir()) == folders


def test_apply_fails_clearly_when_a_physics_run_cannot_be_computed_again(
    tree: dict[str, Any], tmp_path: Path
):
    """A physics run whose model cannot be found is never shown with its old numbers beside the
    new kinematic ones: Apply fails with the run and the reason, and writes nothing."""
    import yaml

    document = yaml.safe_load(tree["config"].read_text())
    record = json.loads(
        next((tree["first"] / "evaluations").glob(f"{SET}-*/evaluation.json")).read_text()
    )
    actors = record["outcome"]["actors"]
    document["models"] = {actor: "moved/model.xml" for actor in actors}
    config = tree["config"].with_name("models moved.yaml")
    config.write_text(yaml.safe_dump(document))
    app = ResultsApp(tree["roots"], state=tmp_path / "state", evaluation_configs=[config])
    served = Client(app)
    try:
        clip = served.json("/api/sets")[0]["clips"][0]
        status, error = served.post(
            f"/sets/{SET}/api/apply", {"clip": clip, "scenario": _handshake()}
        )
        assert status == 409, error
        assert "its physics cannot be computed again" in error["error"]
        assert "model" in error["error"] and "--evaluation-config" in error["error"]
        assert not (app.state / "applied").exists()
    finally:
        served.close()


def test_apply_without_the_simulator_says_what_to_install(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A server started with the core extra only shows saved evaluations; Apply, which computes
    them again, names the extra it needs instead of failing in its child process."""
    from interactionbench.evaluation import errors

    def missing(*, simulation: bool = True) -> None:
        raise errors.EvaluationUnavailable(
            "The evaluator needs mujoco: install interactionbench[evaluation]"
        )

    monkeypatch.setattr(errors, "require_evaluator", missing)
    clip = client.json("/api/sets")[0]["clips"][0]
    status, error = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": _handshake()})
    assert status == 409 and "interactionbench[evaluation]" in error["error"]
    assert not (client.app.state / "applied").exists()


def test_interaction_types_are_written_into_the_state_folder(client: Client):
    status, added = client.post(
        f"/sets/{SET}/api/types", {"name": "Handshake, formal", "based_on": "handshake"}
    )
    assert status == 200 and added["added"] == "handshake_formal"
    assert (client.app.user_dir / "scenarios" / "handshake_formal.yaml").is_file()
    types = client.json(f"/sets/{SET}/api/types")["types"]
    assert "handshake_formal" in [t["id"] for t in types]
    status, error = client.post(f"/sets/{SET}/api/types", {"name": "x", "based_on": "../hug"})
    assert status == 400 and "Traceback" not in json.dumps(error)
    data = client.get(f"/sets/{SET}/data.js")[2].decode()
    assert "handshake_formal" in data  # the page is rebuilt with your type


def test_builder_static_site_and_overview_of_a_set(client: Client, tree: dict[str, Any]):
    clip = client.json("/api/sets")[0]["clips"][0]
    status, _, html = client.get(f"/sets/{SET}/builder.html")
    assert status == 200 and f'value="{clip}"'.encode() in html and b'"api/" + u.slice(5)' in html
    presets = client.get(f"/sets/{SET}/builder_presets.js")[2].decode()
    assert presets.startswith("window.BUILDER_PRESETS = ") and f'"clip": "{clip}"' in presets
    assert client.get(f"/sets/{SET}/builder_spec.js")[0] == 200
    status, _, index = client.get(f"/sets/{SET}/site/")
    assert status == 200 and b"Interaction evaluation viewer" in index
    manifest = json.loads(client.get(f"/sets/{SET}/site/manifest.json")[2])
    runs = manifest["clips"][clip]["runs"]
    assert [r["id"] for r in runs] == ["ib_fixture/kinematic"] and runs[0]["frames"]["gap_cm"]
    overview = client.get(f"/sets/{SET}/site/overview_data.js")[2].decode()
    assert f'"{clip}"' in overview and '"scenario": "handshake"' in overview
    assert str(tree["first"].parent) not in overview and str(Path.home()) not in overview
    assert client.get(f"/sets/{SET}/site/overview.html")[0] == 200
    assert client.get(f"/sets/{SET}/site/../../x")[0] in (400, 404)


# ---- the browser pages under node ------------------------------------------------------------

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
NODE_DOM = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this._text = ''; this.listeners = {}; this.style = {}; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
}
const ids = { 'action-status': new El('div'), 'sets-help': new El('span'), 'runs-help': new El('span'), status: new El('span'), refresh: new El('button'), sets: new El('div'), runs: new El('div'), notes: new El('div'), jobs: new El('div') };
const responses = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), calls = [];
const fetch = async (url, opts) => { calls.push({ url, method: (opts && opts.method) || 'GET', body: opts && opts.body });
  const key = (opts && opts.method === 'POST') ? 'POST ' + url : url; const r = responses[key];
  return { ok: r.status < 400, status: r.status, json: async () => r.body }; };
const document = { createElement: (t) => new El(t), createTextNode: (t) => Object.assign(new El('#text'), { _text: t }), getElementById: (i) => ids[i], addEventListener() {} };
const sb = { document, fetch, console, setTimeout: () => 0, encodeURIComponent, JSON, Promise, Object, window: { addEventListener() {} } };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[4], 'utf8'), sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
setTimeout(async () => {}, 0);
(async () => {
  await new Promise((r) => setImmediate(r)); await new Promise((r) => setImmediate(r)); await new Promise((r) => setImmediate(r));
  const buttons = ids.runs.all((e) => e.tagName === 'button' && /^(Re-evaluate|Evaluate) with/.test(e.textContent));
  const before = { status: ids.status.textContent, sets: ids.sets.textContent, runs: ids.runs.textContent, notes: ids.notes.textContent,
    links: [...ids.runs.all((e) => e.tagName === 'a'), ...ids.sets.all((e) => e.tagName === 'a')].map((a) => a.attrs.href),
    buttons: buttons.map((b) => [b.textContent, 'disabled' in b.attrs]) };
  const enabled = buttons.find((b) => !('disabled' in b.attrs));
  if (enabled) { await enabled.listeners.click(); await new Promise((r) => setImmediate(r)); }
  console.log(JSON.stringify({ before, calls, after: ids.status.textContent }));
})();
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_catalogue_page_renders_runs_and_starts_evaluations(client: Client, tmp_path: Path):
    runs = client.json("/api/runs")
    assert runs["rejected"] == []
    # a folder whose outcome file is a link is reported on the page (see the catalogue tests)
    runs["rejected"] = [{"root": "runs", "folder": "linked", "reason": "not read: run.sqlite3"}]
    responses = {
        "/api/runs": {"status": 200, "body": runs},
        "/api/sets": {"status": 200, "body": client.json("/api/sets")},
        "/api/jobs": {"status": 200, "body": []},
        "POST /api/evaluate": {"status": 202, "body": {"status": "queued", "job": "0" * 16}},
    }
    (tmp_path / "responses.json").write_text(json.dumps(responses))
    (tmp_path / "dom.js").write_text(NODE_DOM)
    from evalkit.resources import PROTOTYPE_DIR

    page = Path(__file__).parents[1] / "src/interactionbench/evaluation/web/results.js"
    result = subprocess.run(
        [
            "node",
            str(tmp_path / "dom.js"),
            str(page),
            str(tmp_path / "responses.json"),
            str(PROTOTYPE_DIR / "js/15_help.js"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    before = out["before"]
    assert before["status"] == "5 runs · 1 evaluation sets"
    assert "unfinished" in before["runs"] and "failed" in before["runs"]
    assert "physics: " in before["runs"] and "of 31 frames observed" in before["runs"]
    assert "null" not in before["notes"]
    assert (
        "Not read" in before["notes"] and "runs: linked (not read: run.sqlite3)" in before["notes"]
    )
    assert f"/sets/{SET}/" in before["links"] and f"/sets/{SET}/site/" in before["links"]
    assert any(link.endswith("/replay.json") for link in before["links"])
    assert any(link.endswith("/files/report.txt") for link in before["links"])
    enabled = [b for b in before["buttons"] if not b[1]]
    disabled = [b for b in before["buttons"] if b[1]]
    assert len(enabled) == 4 and len(disabled) == 1  # the unfinished attempt cannot be evaluated
    assert all(b[0].startswith(("Evaluate with", "Re-evaluate with")) for b in before["buttons"])
    post = [c for c in out["calls"] if c["method"] == "POST"]
    assert len(post) == 1 and post[0]["url"] == "/api/evaluate"
    assert json.loads(post[0]["body"])["config"] == SET
    assert out["after"].startswith(("Evaluation queued", "5 runs"))


PAGE_STUB = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  prepend(...c) { this.append(...c); } replaceWith() {} remove() {}
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  focus() {} value = '';
}
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') };
const body = new El('body');
const document = { body, createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener() {} };
class Img { set src(v) { this._src = v; } get src() { return this._src; } }
const sb = { document, location: { hash: '#viewer', protocol: 'http:', hostname: '127.0.0.1' }, window: { addEventListener() {}, fetch: async () => ({ ok: true, json: async () => ({ types: [] }) }) },
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout: () => 0, clearTimeout() {}, Image: Img, console, URLSearchParams };
sb.window.EM_CONFIG = undefined; vm.createContext(sb);
sb.fetch = sb.window.fetch;
const src = fs.readFileSync(process.argv[2], 'utf8').replace(/window\./g, 'globalThis.window.');
vm.runInContext('globalThis.window = this.window;' + src, sb);
const root = byId.root;
console.log(JSON.stringify({ text: root.textContent, imgs: root.all((e) => e.tagName === 'img').map((e) => e.attrs.alt),
  iframes: root.all((e) => e.tagName === 'iframe').length, options: root.all((e) => e.tagName === 'option').map((e) => [e.textContent, e.attrs.disabled || null]) }));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_results_page_viewer_tab_shows_human_kinematic_and_physics_choices(
    client: Client, tmp_path: Path
):
    (tmp_path / "page.js").write_text(
        "\n".join(served_page_scripts(client, SET)).replace('"use strict";', "")
    )
    (tmp_path / "stub.js").write_text(PAGE_STUB)
    result = subprocess.run(
        ["node", str(tmp_path / "stub.js"), str(tmp_path / "page.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert "Human mocap" in out["text"] and "Retargeted robot" in out["text"]
    assert any("human mocap replay" in (alt or "") for alt in out["imgs"])
    assert "Viewer 2: FIXTURE, kinematic replay" in out["imgs"]  # the kinematic frames
    assert "InteractionBench outcomes" in out["text"]
    # Without a browser viewer build the physics runs have no view, so the page starts with the
    # human and the kinematic reference (rendered frames), and no 3D pane.
    assert _demo(client)["viewer"]["defaults"] == ["human", "ib_fixture:kinematic"]
    assert out["iframes"] == 0


def served_page_scripts(client: Client, name: str) -> list[str]:
    """The set page's scripts as the browser runs them: every script its served index.html loads,
    in page order (the version check first), apart from discovery.js (the live set list)."""
    html = client.get(f"/sets/{name}/")[2].decode()
    order = re.findall(r'<script defer src="([^"]+)"', html)
    assert order[:5] == ["js/00_schemas.js", "config.js", "data.js", "demo.js", "js/00_core.js"]
    return [client.get(f"/sets/{name}/{n}")[2].decode() for n in order if n != "discovery.js"]


def _page_bundle(client: Client, tmp_path: Path) -> Path:
    """The set page as the browser runs it (`served_page_scripts`)."""
    path = tmp_path / "page.js"
    path.write_text("\n".join(served_page_scripts(client, SET)).replace('"use strict";', ""))
    return path


# The page under node with a controllable clock: animation frames run only when the test fires
# them, with the timestamps it chooses, and every exception raised by a frame callback is
# collected (a browser would only log it).
PLAYBACK_STUB = r"""
const fs = require('fs'), vm = require('vm');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; this.value = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  prepend(...c) { this.append(...c); } replaceWith() {} remove() {}
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  focus() {}
  set src(v) { this._src = v; requested.push(v); } get src() { return this._src; }
}
const requested = [];
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') };
const document = { body: new El('body'), createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener() {} };
class Img { set src(v) { this._src = v; requested.push(v); } get src() { return this._src; } }
let clock = 1000, nextId = 1, queue = [];
const sb = { document, location: { hash: '#viewer', protocol: 'http:', hostname: '127.0.0.1' }, window: { addEventListener() {}, fetch: async () => ({ ok: true, json: async () => ({ types: [] }) }) },
  performance: { now: () => clock }, requestAnimationFrame: (f) => { const id = nextId++; queue.push({ id, f }); return id; },
  cancelAnimationFrame: (id) => { queue = queue.filter((x) => x.id !== id); }, setTimeout: () => 0, clearTimeout() {}, Image: Img, console, URLSearchParams };
sb.fetch = sb.window.fetch;
vm.createContext(sb);
const src = fs.readFileSync(process.argv[2], 'utf8').replace(/window\./g, 'globalThis.window.');
vm.runInContext('globalThis.window = this.window;' + src, sb);
const errors = [], root = byId.root;
const fire = (ts) => { const due = queue; queue = []; for (const x of due) { try { x.f(ts); } catch (e) { errors.push(String(e && e.stack || e)); } } };
const click = (label) => { const b = root.all((e) => e.tagName === 'button' && e.textContent === label)[0]; if (!b) throw new Error('no button ' + label); try { b.listeners.click(); } catch (e) { errors.push(String(e && e.stack || e)); } };
const state = (note) => ({ note, ...vm.runInContext('({ frame: vw().frame, play: vw().play, n: ui.v.g.n, fps: ui.v.g.fps, text: ui.v.text.textContent, queued: 0 })', sb), queued: queue.length });
const at = (f) => vm.runInContext('vw().frame = ' + JSON.stringify(f) + '; vsync(); ui.v.text.textContent', sb);
const out = [];
out.push(state('start'));
clock = 1000; click('Play');                         // Play at t = 1000 ms
fire(950); out.push(state('stale timestamp, older than Play'));
fire(900); out.push(state('older still'));
fire(1100); out.push(state('100 ms later'));
fire(NaN); out.push(state('not a number'));
click('Pause'); click('Play'); click('Pause'); click('Play'); out.push(state('rapid pause and play'));
fire(1150); fire(1120); out.push(state('one loop only, never backwards'));
const before = vm.runInContext('vw().frame', sb);
vm.runInContext('vw().speed = Number.NaN', sb); fire(1300); out.push(state('a speed that is not a number'));
vm.runInContext('vw().speed = 1', sb);
fire(1e9); out.push(state('far past the end'));
// a series with a gap and a series shorter than the timeline: the readout says "no data", never another frame's value
const key = vm.runInContext('candKey(anyRun(vw().tiles[vw().from - 1]))', sb);
vm.runInContext('(() => { const c = shown()[0].curves.candidates[' + JSON.stringify(key) + ']; c.values[5] = null; c.values[6] = Number.NaN; })()', sb);
const gap = [at(5), at(6), at(-3), at(Number.NaN), at(4.6)];
vm.runInContext('(() => { const c = shown()[0].curves.candidates[' + JSON.stringify(key) + ']; c.values = c.values.slice(0, 10); })()', sb);
const short = [at(20), at(9)];
console.log(JSON.stringify({ out, before, gap, short, errors, requested, key }));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


@needs_node
def test_the_shared_timeline_stays_on_real_frames_whatever_the_animation_clock_does(
    client: Client, tmp_path: Path
):
    """An animation frame's timestamp can be older than the moment Play was pressed (it marks the
    start of the frame that was already queued): the timeline must never go below frame 0, a
    readout must never format a sample that does not exist, quick Pause/Play must not start two
    loops, and the frames requested from the server must be real frame files."""
    (tmp_path / "stub.js").write_text(PLAYBACK_STUB)
    result = subprocess.run(
        ["node", str(tmp_path / "stub.js"), str(_page_bundle(client, tmp_path))],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    run = json.loads(result.stdout)
    assert run["errors"] == []
    states = {s["note"]: s for s in run["out"]}
    n = states["start"]["n"]
    assert n == 31
    for state in run["out"]:
        assert 0 <= state["frame"] <= n - 1, state
        assert "Frame -" not in state["text"] and "NaN" not in state["text"], state
    assert states["stale timestamp, older than Play"]["frame"] == 0
    assert states["older still"]["frame"] == 0
    # the loop's clock starts at its first frame (950 ms): 150 ms later is 0.15 s of frames
    step = 0.15 * states["start"]["fps"]
    assert states["100 ms later"]["frame"] == pytest.approx(step)
    assert states["not a number"]["frame"] == pytest.approx(step)
    assert states["rapid pause and play"]["queued"] == 1 and states["rapid pause and play"]["play"]
    loop = states["one loop only, never backwards"]
    assert loop["frame"] == pytest.approx(step)  # a new loop starts its own clock: no jump
    assert states["a speed that is not a number"]["frame"] == run["before"]
    end = states["far past the end"]
    assert end["frame"] == n - 1 and end["play"] is False and end["queued"] == 0
    assert "Hand gap now" in states["100 ms later"]["text"]
    gap5, gap6, below, nan, rounded = run["gap"]
    assert "Frame 5 of 31" in gap5 and "Hand gap now: no data" in gap5
    assert "Frame 6 of 31" in gap6 and "Hand gap now: no data" in gap6
    assert "Frame 0 of 31" in below and "Frame 0 of 31" in nan
    assert "Frame 5 of 31" in rounded  # 4.6 rounds to the gap frame: still no neighbour's value
    assert "Hand gap now: no data" in rounded
    assert "Frame 20 of 31" in run["short"][0] and "Hand gap now: no data" in run["short"][0]
    assert "Hand gap now: no data" not in run["short"][1]
    frames = [u for u in run["requested"] if u and u.startswith("frames/")]
    assert frames and all(
        re.fullmatch(r"frames/[^/]+/[^/]+/\d{4}\.jpg(\?v=[0-9a-f]{16})?", u) for u in frames
    ), [u for u in frames if "-" in u.split("/")[-1]]


# The set page under node, talking to the real results server over HTTP (same origin), driven
# through its own controls; downloads are captured (base64) so the test can open them.
LIVE_STUB = r"""
const fs = require('fs'), vm = require('vm'), http = require('http');
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.className = ''; this._text = ''; this.style = { setProperty() {} }; this.listeners = {}; this.value = ''; this.disabled = false; this.hidden = false; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, f) { this.listeners[k] = f; }
  append(...c) { for (const x of c) this.children.push(typeof x === 'string' ? Object.assign(new El('#text'), { _text: x }) : x); }
  prepend(...c) { this.append(...c); } replaceWith() {} remove() {}
  replaceChildren(...c) { this.children = []; this.append(...c); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  all(f, out = []) { for (const c of this.children) { if (f(c)) out.push(c); c.all(f, out); } return out; }
  focus() {} click() { if (this.tagName === 'a') downloads.push({ name: this.attrs.download, data: blobs[this.attrs.href] }); }
}
const [page, base, specFile] = process.argv.slice(2), spec = JSON.parse(fs.readFileSync(specFile, 'utf8'));
const byId = { top: new El('header'), tabs: new El('nav'), root: new El('main') }, downloads = [], blobs = {}, calls = [];
let blobId = 0;
const document = { body: new El('body'), createElement: (t) => new El(t), createElementNS: (n, t) => new El(t), getElementById: (i) => byId[i], addEventListener() {} };
class Img { set src(v) { this._src = v; } get src() { return this._src; } }
const fetch = (u, o) => new Promise((resolve, reject) => {
  const url = new URL(u, base), body = o && o.body ? Buffer.from(o.body) : null;
  const headers = { ...((o && o.headers) || {}), Origin: url.origin, ...(body ? { 'Content-Length': body.length } : {}) };
  const req = http.request(url, { method: (o && o.method) || 'GET', headers }, (res) => {
    let data = ''; res.setEncoding('utf8'); res.on('data', (c) => { data += c; });
    res.on('end', () => { calls.push({ url: url.pathname, status: res.statusCode, body: o && o.body ? JSON.parse(o.body) : null, response: data.length < 4e6 ? JSON.parse(data) : null }); resolve({ ok: res.statusCode < 400, status: res.statusCode, json: async () => JSON.parse(data) }); });
  });
  req.on('error', reject); if (body) req.write(body); req.end();
});
const sb = { document, location: { hash: '', protocol: 'http:', hostname: '127.0.0.1' }, addEventListener() {}, fetch,
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout: () => 0, clearTimeout() {}, Image: Img, console, URLSearchParams, TextEncoder, XMLSerializer: class {},
  Blob: class { constructor(parts) { this.parts = parts; } }, URL: { createObjectURL: (b) => { const k = 'blob:' + (blobId++); blobs[k] = Buffer.concat(b.parts.map((p) => Buffer.from(p))).toString('base64'); return k; }, revokeObjectURL() {} } };
sb.window = sb;
vm.createContext(sb);
vm.runInContext(fs.readFileSync(page, 'utf8'), sb);
const root = byId.root, lab = (e) => e.attrs['aria-label'];
const find = (pred, what) => { const el = root.all(pred)[0]; if (!el) throw new Error('not found: ' + what + '\n' + root.textContent.slice(0, 3000)); return el; };
(async () => {
  const snaps = [];
  await new Promise((r) => setImmediate(r));
  for (const a of spec.actions) {
    if (a.hash !== undefined) { sb.location.hash = a.hash; vm.runInContext('render()', sb); }
    if (a.button !== undefined) { const el = find((e) => e.tagName === 'button' && e.textContent.startsWith(a.button) && !(a.enabled && e.disabled), 'button ' + a.button); await el.listeners.click(); }
    if (a.change !== undefined) { const el = find((e) => (e.tagName === 'input' || e.tagName === 'select') && lab(e) === a.change, 'control ' + a.change); await el.listeners.change({ target: a.target, currentTarget: el }); }
    if (a.input !== undefined) { const el = find((e) => e.tagName === 'input' && lab(e) === a.input, 'input ' + a.input); await el.listeners.input({ target: { value: a.value } }); }
    if (a.eval !== undefined) { snaps.push({ eval: vm.runInContext(a.eval, sb) }); continue; }
    await new Promise((r) => setImmediate(r));
    snaps.push({ hash: sb.location.hash, text: root.textContent, buttons: root.all((e) => e.tagName === 'button').map((e) => [e.textContent, !!e.disabled]) });
  }
  console.log(JSON.stringify({ snaps, calls: calls.filter((c) => c.url.endsWith('/api/apply')), downloads }));
})().catch((e) => { console.error(String(e && e.stack || e)); process.exit(1); });
"""  # noqa: E501 (embedded JavaScript kept on long lines)


# What the page shows after Apply, read in the page itself.
SAME_BLOCKS = (
    "JSON.stringify(physTiles(vw()).map((tl) => [tl.mode, "
    "physBlock(tl) === st.applied.physics[tl.method][tl.mode]]))"
)
SHOWN_MEANS = (
    "JSON.stringify(physTiles(vw()).map((tl) => "
    "fmt(physBlock(tl).interaction.hand_gap_cm.physics_window_mean)))"
)
APPLIED_TABLE = "runOf(vw().tiles[1]).t === st.applied.table && !!st.applied.table.curves"
RESET = (
    "st.applied === null && physBlock(vw().tiles[2]) === "
    "DEMO.physics[vw().tiles[2].clip][vw().tiles[2].method][vw().tiles[2].mode]"
)


def _viewer_build(folder: Path) -> Path:
    """A stand-in browser viewer build whose manifest the server accepts (no Godot needed)."""
    import hashlib

    from interactionbench.evaluation import web_runtime

    folder.mkdir()
    files = {}
    for name in ("index.html", "index.js", "index.wasm", "index.pck"):
        (folder / name).write_bytes(name.encode())
        files[name] = hashlib.sha256(name.encode()).hexdigest()
    (folder / "runtime.json").write_text(
        json.dumps({"schema": web_runtime.SCHEMA, "identity": _identity(), "files": files})
    )
    return folder


@needs_node
def test_the_rules_tab_apply_drives_viewer_results_and_export(tree: dict[str, Any], tmp_path: Path):
    """The visible Apply of the Rules tab: edit the trigger (how close, how long) and the hold
    (frames in a row, success distance), press Apply, and every view of the clip follows the
    numbers the server computed again: the Viewer's physics cards for two physics runs, the
    Results charts' table, and each export (physics CSV with both run IDs, report.json records,
    the scenario file). Nothing old is shown as applied; Reset restores the evaluated numbers."""
    import base64
    import io
    import zipfile

    app = ResultsApp(tree["roots"], state=tmp_path / "state", web_viewer=_viewer_build(
        tmp_path / "viewer build"))  # fmt: skip
    served = Client(app)
    try:
        demo = _demo(served)
        clip = next(iter(demo["frames"]))
        modes = [m for m in demo["viewer"]["modes"] if m != "kinematic"]
        second = next(m for m in modes if f"ib_fixture:{m}" not in demo["viewer"]["defaults"])
        page = _page_bundle(served, tmp_path)
        spec = {
            "actions": [
                {"hash": "#rules"},
                {"button": "Next: When it happens"},
                {"change": "How close", "target": {"value": "28"}},
                {"change": "How long", "target": {"value": "3"}},
                {"button": "Next: How long it holds"},
                {"input": "Frames in a row", "value": "4"},
                {"change": "Success distance", "target": {"value": "25"}},
                {"button": f"Apply to clip {clip}", "enabled": True},
                {"hash": "#viewer"},
                {"button": "4"},
                {"button": "Retargeted robot: one method"},
                {"change": "Physics run of viewer 4", "target": {"value": second}},
                {"button": "Done"},
                {"eval": SAME_BLOCKS},
                {"eval": APPLIED_TABLE},
                {"eval": SHOWN_MEANS},
                {"hash": "#results"},
                {"button": "Export"},
                {"change": "Full results (report.json)", "target": {"checked": True}},
                {"change": "Scenario and rules files", "target": {"checked": True}},
                {"button": "Download", "enabled": True},
                {"hash": "#viewer"},
                {"button": "Reset to default"},
                {"eval": RESET},
            ]
        }
        (tmp_path / "spec.json").write_text(json.dumps(spec))
        (tmp_path / "live.js").write_text(LIVE_STUB)
        done = subprocess.run(
            ["node", str(tmp_path / "live.js"), str(page), f"{served.base}/sets/{SET}/",
             str(tmp_path / "spec.json")],
            capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        run = json.loads(done.stdout)
    finally:
        served.close()
    snaps = run["snaps"]
    (call,) = run["calls"]
    assert call["status"] == 200, call["response"]
    sent = call["body"]
    assert set(sent) == {"clip", "scenario"} and sent["clip"] == clip
    assert (
        sent["scenario"]["trigger"]["tau_m"] == 0.28
        and sent["scenario"]["trigger"]["k_frames"] == 3
    )
    assert sent["scenario"]["success"]["dist_m"] == 0.25
    assert sent["scenario"]["success"]["min_frames"] == 4
    applied = call["response"]
    rules = snaps[7]["text"]
    assert f"Scenario applied to clip {clip}" in rules and f"applied to clip {clip}" in rules
    assert "3 physics runs read again from their outcomes" in rules
    # A legacy scenario keeps its consecutive-frame rule until share is selected explicitly.
    assert "share_of_window" not in sent["scenario"]["success"]
    assert "Not applied (not part of the scenario format)" not in rules
    assert "not connected" not in rules
    tiles = json.loads(snaps[13]["eval"])
    assert len(tiles) == 2 and all(same for _, same in tiles) and {m for m, _ in tiles} >= {second}
    assert snaps[14]["eval"] is True
    shown = json.loads(snaps[15]["eval"])
    viewer = snaps[12]["text"]
    for value in shown:
        assert f"physics output {value}" in viewer
    blocks = demo["physics"][clip]["ib_fixture"]
    stored = {m: blocks[m]["interaction"]["hand_gap_cm"]["physics_window_mean"] for m in modes}
    for mode, block in applied["physics"]["ib_fixture"].items():
        assert block["interaction"]["hand_gap_cm"]["physics_window_mean"] != stored[mode]
    (download,) = run["downloads"]
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(download["data"])))
    names = archive.namelist()
    physics_csv = archive.read(
        next(n for n in names if n.endswith("_physics_results.csv"))
    ).decode()
    run_ids = {b["source"]["run_id"] for b in applied["physics"]["ib_fixture"].values()}
    assert sum(f"run_id={r}" in physics_csv for r in run_ids) >= 1
    assert physics_csv.count("applied_scenario=applied/") >= 2
    import csv

    rows = list(
        csv.DictReader(line for line in physics_csv.splitlines() if not line.startswith("#"))
    )
    means = sorted(
        float(r["value"]) for r in rows if r["metric"] == "Hand gap, window mean, physics output"
    )
    expected = sorted(
        applied["physics"]["ib_fixture"][mode]["interaction"]["hand_gap_cm"]["physics_window_mean"]
        for mode, _ in tiles
    )
    assert means == pytest.approx(expected) and len(means) == 2
    records = json.loads(archive.read(next(n for n in names if n.endswith("_report.json"))))
    assert records and all(r["result"]["scenario"]["tau_m"] == 0.28 for r in records)
    scenario = archive.read(next(n for n in names if n.endswith("_scenario.yaml"))).decode()
    assert '"tau_m": 0.28' in scenario and scenario == applied["scenario_yaml"]
    assert snaps[-1]["eval"] is True  # Reset: the evaluated numbers are back


def test_results_command_is_wired_to_the_server(tree: dict[str, Any], tmp_path: Path, monkeypatch):
    from interactionbench import cli
    from interactionbench.evaluation import server

    seen: dict[str, Any] = {}

    def fake(runs: Any, **options: Any) -> int:
        seen.update(options, runs=runs)
        return 0

    monkeypatch.setattr(server, "serve_results", fake)
    code = cli.main(
        ["results", "--runs", str(tree["roots"][0]), "--runs", str(tree["roots"][1]),
         "--port", "0", "--max-depth", "3", "--state", str(tmp_path / "s"),
         "--evaluation-config", str(tree["config"])]
    )  # fmt: skip
    assert code == 0 and seen["runs"] == tree["roots"] and seen["max_depth"] == 3
    assert seen["port"] == 0 and seen["evaluation_configs"] == [tree["config"]]


def test_outcome_files_are_never_written_by_the_server(tree: dict[str, Any], tmp_path: Path):
    stamps = {
        run: {name: (run / name).read_bytes() for name in (OUTCOME_FILE, ATTEMPT_FILE)}
        for run in (tree["first"], tree["second"], tree["short"], tree["failed"])
    }
    app = ResultsApp(tree["roots"], state=tmp_path / "state")
    served = Client(app)
    try:
        for run in served.json("/api/runs")["runs"]:
            served.get(f"/api/runs/{run['run']}")
            served.get(f"/api/runs/{run['run']}/replay.json")
        served.get(f"/sets/{SET}/site/")
    finally:
        served.close()
    for run, files in stamps.items():
        for name, data in files.items():
            assert (run / name).read_bytes() == data
    assert os.listdir(tree["first"]).count("replay") == 0


# ---- request paths never reach a header; unsafe Outcome files; damaged records ---------------


def test_path_components_with_control_characters_never_reach_a_header(client: Client):
    from interactionbench.evaluation.server import HTTPError

    for target in (
        "/sets/x%0d%0aX-Injected:%20yes",
        "/sets/x%0aX-Injected:%20yes/",
        "/sets/%0d%0a/index.html",
        "/api/runs/r%0d%0a",
        "/sets/a%09b",
        "/sets/%ff%fe",
        "/sets/..%2f..%2fx",
    ):
        with pytest.raises(HTTPError) as error:
            client.app.handle("GET", target, None)
        assert error.value.status in (400, 404), target
    redirect = client.app.handle("GET", f"/sets/{SET}", None)
    assert redirect.status == 301 and redirect.headers["Location"] == f"/sets/{SET}/"
    # over HTTP: the encoded CR LF in the request line never becomes a response header
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", client.port, timeout=30)
    connection.request("GET", "/sets/x%0d%0aX-Injected:%20yes")
    response = connection.getresponse()
    assert response.status in (400, 404) and response.getheader("X-Injected") is None
    assert response.getheader("Location") is None
    connection.close()


@pytest.mark.parametrize(
    "linked", [OUTCOME_FILE, ATTEMPT_FILE, "reference.json", f"{OUTCOME_FILE}-wal"]
)
def test_an_outcome_with_any_linked_file_is_never_listed_or_read(
    tree: dict[str, Any], tmp_path: Path, linked: str
):
    """Copied regular markers beside one linked Outcome file (here pointing at a completed
    Outcome outside the run folder) do not make a readable Outcome: the folder is reported, never
    listed, validated or summarized."""
    from interactionbench.evaluation.catalog import Entry, run_key

    root = tmp_path / "mixed"
    folder = root / "copy"
    shutil.copytree(tree["first"], folder)
    target = tree["first"] / linked
    if not target.exists():
        target = tmp_path / "outside" / linked
        target.parent.mkdir()
        target.write_bytes(b"x")
    (folder / linked).unlink(missing_ok=True)
    (folder / linked).symlink_to(target)
    catalog = Catalog([root])
    assert catalog.entries() == []
    assert catalog.rejected == [
        {"root": "mixed", "folder": "copy", "reason": catalog.rejected[0]["reason"]}
    ]
    assert linked in catalog.rejected[0]["reason"]
    entry = Entry(run_key(catalog.roots[0], folder), catalog.roots[0], folder)
    assert not catalog.valid(entry)
    assert catalog.summary(entry)["classification"] == "unreadable"
    assert catalog.evaluations(entry) == [] and catalog.entry(entry.run_key) is None
    app = ResultsApp([root], state=tmp_path / "state")
    try:
        listing = app.runs()
        assert listing["runs"] == [] and listing["rejected"][0]["folder"] == "copy"
        assert app.sets() == []
    finally:
        app.close()


def test_a_marker_swapped_for_a_link_after_the_scan_is_not_read(
    tree: dict[str, Any], tmp_path: Path
):
    root = tmp_path / "swap"
    shutil.copytree(tree["first"], root / "pd")
    catalog = Catalog([root])
    (entry,) = catalog.entries()
    assert catalog.valid(entry)
    (root / "pd" / OUTCOME_FILE).unlink()
    (root / "pd" / OUTCOME_FILE).symlink_to(tree["second"] / OUTCOME_FILE)
    assert not catalog.valid(entry) and catalog.entry(entry.run_key) is None
    assert catalog.summary(entry)["classification"] == "unreadable"


def test_an_outcome_folder_may_have_any_name(tree: dict[str, Any], tmp_path: Path):
    """A run ID such as `scene`, `replay` or `evaluations` is listed; only the derived folders
    below a non-Outcome folder are never searched."""
    root = tmp_path / "names"
    for name in ("scene", "replay", "evaluations"):
        shutil.copytree(tree["first"], root / "study" / name)
    (root / "study" / "replay-like" / "scene" / "deeper").mkdir(parents=True)
    assert [e.relative for e in Catalog([root]).entries()] == [
        "study/evaluations",
        "study/replay",
        "study/scene",
    ]


def _damaged(record: dict[str, Any], damage: str) -> Any:
    if damage == "results-not-object":
        record["results"] = ["invalid"]
    elif damage == "viewer-not-object":
        record["results"]["viewer"] = []
    elif damage == "viewer-frames":
        record["results"]["viewer"]["kinematic"]["frames"] = "31"
    elif damage == "identity":
        record["identity"] = "x"
    elif damage == "outcome-list":
        record["outcome"] = []
    elif damage == "outcome-no-clip":
        record["outcome"] = {"method": "x"}
    elif damage == "outputs-list":
        record["outputs"] = []
    elif damage == "output-entry":
        record["outputs"]["report.txt"] = "not an object"
    elif damage == "status":
        record["status"] = "finished"
    elif damage == "evaluation-id":
        record["evaluation_id"] = 5
    elif damage == "finished-at":
        record["finished_at"] = 5
    elif damage == "array":
        return [record]
    elif damage == "not-json":
        return None
    return record


@pytest.mark.parametrize(
    "damage",
    [
        "results-not-object", "viewer-not-object", "viewer-frames", "identity", "outcome-list",
        "outcome-no-clip", "outputs-list", "output-entry", "status", "evaluation-id",
        "finished-at", "array", "not-json",
    ],
)  # fmt: skip
def test_one_damaged_evaluation_record_is_reported_alone(
    tree: dict[str, Any], tmp_path: Path, damage: str
):
    from interactionbench.evaluation import list_evaluations

    root = tmp_path / "damaged"
    shutil.copytree(tree["first"], root / "pd")
    good = next((root / "pd" / "evaluations").glob(f"{SET}-*"))
    bad = good.with_name(f"{SET}-{'b' * 16}")
    shutil.copytree(good, bad)
    record = json.loads((bad / "evaluation.json").read_text())
    written = _damaged(record, damage)
    (bad / "evaluation.json").write_text("{not json" if written is None else json.dumps(written))
    app = ResultsApp([root], state=tmp_path / "state")
    try:
        (run,) = app.runs()["runs"]
        rows = {row["status"]: row for row in run["evaluations"]}
        assert set(rows) == {"completed", "invalid"}, run["evaluations"]
        assert rows["invalid"]["reason"].startswith("the evaluation record is damaged")
        assert rows["invalid"]["outputs"] == [] and rows["invalid"]["clip"] is None
        detail = app.evaluation(run["run"], rows["invalid"]["evaluation_key"])
        assert detail["status"] == "invalid" and detail["valid"] is False and detail["problems"]
        assert app.evaluation(run["run"], rows["completed"]["evaluation_key"])["valid"] is True
        assert app.sets() == [{"name": SET, "outcomes": 1, "clips": [rows["completed"]["clip"]]}]
        assert app.page(SET).items[0].folder == good
        with pytest.raises(Exception, match="unknown evaluation|no such file|lists no such"):
            app.evaluation_file(run["run"], rows["invalid"]["evaluation_key"], "report.txt")
    finally:
        app.close()
    statuses = sorted(row["status"] for row in list_evaluations(root / "pd"))
    assert statuses == ["completed", "invalid"]


NESTED_DAMAGE = {
    "viewer-frames-object": lambda r: r["results"]["viewer"].update(frames={"invalid": 1}),
    "viewer-fps-text": lambda r: r["results"]["viewer"].update(fps="30"),
    "viewer-fps-zero": lambda r: r["results"]["viewer"].update(fps=0),
    "kinematic-file": lambda r: r["results"]["viewer"]["kinematic"].update(file=5),
    "physics-frames-negative": lambda r: r["results"]["viewer"]["physics"].update(frames=-1),
    "scene-assets": lambda r: r["results"]["viewer"].update(
        scene={"status": "available", "assets": ["x"]}
    ),
    "model-status": lambda r: r["results"]["viewer"].update(model={"status": 1}),
    "frames-status": lambda r: r["results"]["frames"].update(status=["available"]),
    "human-label": lambda r: r["results"].update(human={"label": {"x": 1}}),
    "retargeter-name": lambda r: r["results"].update(retargeter={"name": ["gmr"]}),
    "clip-fps": lambda r: r["results"]["clip"].update(fps="30"),
    "clip-frames": lambda r: r["results"]["clip"].update(frames=1.5),
    "options-text": lambda r: r["results"]["options"].update(theta_m_s="fast"),
    "profiles-numbers": lambda r: r["results"].update(profiles=[1]),
    "curves-file": lambda r: r["results"]["curves"].update(file=3),
    "physics-coverage": lambda r: r["results"]["physics"].update(coverage=[]),
    "clip-path": lambda r: r["outcome"].update(clip="../x"),
    "method-separator": lambda r: r["outcome"].update(method="ib_fixture~abcdef"),
}


@pytest.mark.parametrize("damage", sorted(NESTED_DAMAGE))
def test_a_record_with_a_malformed_nested_field_is_left_out_with_a_visible_reason(
    tree: dict[str, Any], tmp_path: Path, damage: str
):
    """Every nested field the page, the site and Apply read is checked: a record such as
    results.viewer.frames = {"invalid": 1} is reported (catalogue and set page) and left out,
    while the other Outcome of the set is still shown."""
    from interactionbench.evaluation.artifacts import record_problems

    root = tmp_path / "nested"
    shutil.copytree(tree["first"], root / "good" / "pd")
    shutil.copytree(tree["second"], root / "bad" / "pd")
    result = next((root / "bad" / "pd" / "evaluations").glob(f"{SET}-*"))
    record = json.loads((result / "evaluation.json").read_text())
    assert record_problems(record) == []
    NESTED_DAMAGE[damage](record)
    assert record_problems(record), damage
    (result / "evaluation.json").write_text(json.dumps(record))
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        assert [i.entry.directory for i in page.items] == [root / "good" / "pd"]
        demo = _demo(served)
        assert demo["left_out"] and demo["left_out"][0]["run"] == "nested: bad/pd"
        assert demo["left_out"][0]["reason"].startswith("the record is damaged")
        assert "Left out of this set: nested: bad/pd (the record is damaged" in demo["banner"]
        rows = next(r for r in app.runs()["runs"] if r["folder"] == "bad/pd")["evaluations"]
        assert [row["status"] for row in rows] == ["invalid"]
        assert served.get(f"/sets/{SET}/data.js")[0] == 200
        assert served.get(f"/sets/{SET}/site/manifest.json")[0] == 200
    finally:
        served.close()


def test_absent_and_unavailable_result_blocks_are_legitimate(tree: dict[str, Any], tmp_path: Path):
    """A result without a viewer, rendered frames, curves, human label or retargeter, or whose
    views are unavailable with a reason, is sound: the page shows it and says why each view is
    missing."""
    from interactionbench.evaluation.artifacts import record_problems

    root = tmp_path / "absent"
    shutil.copytree(tree["first"], root / "a" / "pd")
    shutil.copytree(tree["second"], root / "b" / "pd")
    first = next((root / "a" / "pd" / "evaluations").glob(f"{SET}-*"))
    second = next((root / "b" / "pd" / "evaluations").glob(f"{SET}-*"))

    def absent(record: dict[str, Any]) -> None:
        for key in ("viewer", "frames", "curves", "human", "retargeter"):
            record["results"].pop(key, None)

    def unavailable(record: dict[str, Any]) -> None:
        missing = {"status": "not_available", "reason": "not made in this test"}
        record["results"]["viewer"].update(kinematic=missing, physics=missing, model=missing)
        record["results"]["viewer"]["scene"] = {"status": "none", "reason": "no saved scene"}
        record["results"]["frames"] = {"status": "not_requested", "reason": "options.frames"}
        record["results"]["physics"] = {"status": "not_available", "reason": "not simulated"}

    _edit_record(first, absent)
    _edit_record(second, unavailable)
    for folder in (first, second):
        assert record_problems(json.loads((folder / "evaluation.json").read_text())) == []
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        assert len(page.items) == 2
        demo = _demo(served)
        assert demo["left_out"] == [] and "Left out" not in demo["banner"]
        clip = next(iter(demo["choices"]))
        why = demo["choices"][clip]["ib_fixture"]["kinematic"]
        assert why.startswith("no view of this kinematic reference")
        assert demo["frames"] == {}  # neither result kept rendered frames
    finally:
        served.close()


# ---- document versions (evalkit.schemas) -----------------------------------------------------

V1 = {
    "report": "interaction-eval.report.v1",
    "physics_ib": "interaction-eval.physics-ib.v1",
    "gap_curves": "interaction-eval.gap-curves.v1",
    "page_data": "interaction-eval.page-data.v1",
}


def _first(document: Any, family: str) -> bool:
    """The document starts with its current schema and version."""
    return list(document)[:2] == ["schema", "schema_version"] and (
        document["schema"],
        document["schema_version"],
    ) == (V1[family], 1)


def _unstamped(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _unstamped(v) for k, v in value.items() if k not in ("schema", "schema_version")}
    if isinstance(value, list):
        return [_unstamped(v) for v in value]
    return value


def _replace_output(result: Path, name: str, edit: Any) -> None:
    """Change one stored output with `edit` and list its new bytes in the record, so the record
    and the files stay consistent and only the content differs."""
    from interactionbench.evaluation.artifacts import file_digest

    path = result / name
    path.write_text(json.dumps(edit(json.loads(path.read_text()))))
    entry: dict[str, Any] = {}
    _edit_record(result, lambda r: entry.update(r["outputs"][name]))
    entry["sha256"] = file_digest(path)
    if "size" in entry:
        entry["size"] = path.stat().st_size
    _edit_record(result, lambda r: r["outputs"][name].update(entry))


def test_saved_results_and_their_page_carry_their_versions_first(
    client: Client, tree: dict[str, Any]
):
    """What an evaluation writes (each report record, each of its physics blocks, its curves) and
    what the results page embeds (the page data, its records, the combined curves, each physics
    block shown) all start with their current schema and version."""
    folder = next((tree["first"] / "evaluations").glob(f"{SET}-*"))
    records = json.loads((folder / "report.json").read_text())
    blocks = [b for r in records for b in r["result"].get("physics_ib", {}).values()]
    assert records and blocks and all(_first(r, "report") for r in records)
    assert all(_first(b, "physics_ib") for b in blocks)
    assert _first(json.loads((folder / "gap_curves.json").read_text()), "gap_curves")
    data = _page_data(client)
    assert _first(data, "page_data") and all(_first(r, "report") for r in data["reports"])
    curves = [t["curves"] for t in data["tables"] if "curves" in t]
    assert curves and all(_first(c, "gap_curves") for c in curves)
    shown = [
        b for byc in _demo(client)["physics"].values() for m in byc.values() for b in m.values()
    ]
    assert shown and all(_first(b, "physics_ib") for b in shown)


def test_legacy_results_without_versions_give_the_same_page(tree: dict[str, Any], tmp_path: Path):
    """The same evaluation saved before versions existed (no stamp in its report records,
    physics blocks or curves; record and files consistent) is shown, and gives the page the
    current one gives."""
    pages = []
    root = tmp_path / "saved"
    shutil.copytree(tree["first"], root / "x" / "pd")
    result = next((root / "x" / "pd" / "evaluations").glob(f"{SET}-*"))
    for name in ("current", "legacy"):  # the same folder, then its stamps removed in place
        if name == "legacy":
            for output in ("report.json", "gap_curves.json"):
                _replace_output(result, output, _unstamped)
            assert "schema_version" not in (result / "report.json").read_text()
        app = ResultsApp([root], state=tmp_path / f"state-{name}")
        served = Client(app)
        try:
            assert [i.folder for i in app.page(SET).items] == [result]
            assert _demo(served)["left_out"] == []
            pages.append((_page_data(served), _demo(served)["physics"]))
        finally:
            served.close()
    (data, physics), (old_data, old_physics) = pages
    assert _first(old_data, "page_data")  # the page is written in the current version
    assert _unstamped(old_data) == _unstamped(data) and _unstamped(old_physics) == _unstamped(
        physics
    )


NEWER = {
    "newer report record": (
        "report.json",
        lambda rs: [{**r, "schema": "interaction-eval.report.v2", "schema_version": 2} for r in rs],
        "report.json: report data is schema version 2; this evaluator reads up to version 1",
    ),
    "newer physics block": (
        "report.json",
        lambda rs: [
            {
                **r,
                "result": {
                    **r["result"],
                    "physics_ib": {
                        k: {**b, "schema": "interaction-eval.physics-ib.v2", "schema_version": 2}
                        for k, b in r["result"].get("physics_ib", {}).items()
                    },
                },
            }
            for r in rs
        ],
        "report.json: physics_ib pd: physics_ib data is schema version 2; this evaluator reads up "
        "to version 1",
    ),
    "foreign report record": (
        "report.json",
        lambda rs: [{**r, "schema": "interaction-eval.page-data.v1"} for r in rs],
        'report.json: report data has schema "interaction-eval.page-data.v1", not '
        "interaction-eval.report.vN",
    ),
    "newer curves": (
        "gap_curves.json",
        lambda c: {**c, "schema": "interaction-eval.gap-curves.v7", "schema_version": 7},
        "gap_curves.json: gap_curves data is schema version 7; this evaluator reads up to "
        "version 1",
    ),
    "unstamped version": (
        "gap_curves.json",
        lambda c: {k: v for k, v in c.items() if k != "schema"},
        "gap_curves.json: gap_curves data has schema_version but no schema",
    ),
}


@pytest.mark.parametrize("change", sorted(NEWER))
def test_a_newer_or_foreign_result_is_left_out_with_its_versions_named(
    tree: dict[str, Any], tmp_path: Path, change: str
):
    """A result whose report record, physics block or curves are of a newer version or another
    schema (record and files consistent) is left out of the set with that reason, naming no local
    path; its valid neighbour is shown and the page, its data and its site are served."""
    output, edit, reason = NEWER[change]
    root = tmp_path / "versions"
    shutil.copytree(tree["first"], root / "good" / "pd")
    shutil.copytree(tree["second"], root / "newer" / "pd")
    result = next((root / "newer" / "pd" / "evaluations").glob(f"{SET}-*"))
    _replace_output(result, output, edit)
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        assert [i.entry.directory for i in app.page(SET).items] == [root / "good" / "pd"]
        demo = _demo(served)
        assert demo["left_out"] == [{"run": "versions: newer/pd", "reason": reason}]
        assert str(tmp_path) not in json.dumps(demo)
        for name in ("data.js", "demo.js", "js/00_schemas.js", "site/manifest.json"):
            assert served.get(f"/sets/{SET}/{name}")[0] == 200, name
    finally:
        served.close()


def test_apply_answers_carry_versions_and_a_newer_answer_is_refused(
    client: Client, tree: dict[str, Any], monkeypatch: pytest.MonkeyPatch
):
    """Apply's answer (page data, its tables' curves, the report records, each evaluation's
    records and curves, each physics block) is stamped. When the job writes a newer report the
    request fails with the versions named, its folder is removed and the page is unchanged."""
    from evalkit.schemas import SchemaError
    from interactionbench.evaluation import server

    clip = client.json("/api/sets")[0]["clips"][0]
    status, body = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": _handshake()})
    assert status == 200, body
    assert _first(body["data"], "page_data") and all(_first(r, "report") for r in body["reports"])
    assert all(_first(t["curves"], "gap_curves") for t in body["data"]["tables"] if "curves" in t)
    blocks = [b for modes in body["physics"].values() for b in modes.values()]
    assert blocks and all(_first(b, "physics_ib") for b in blocks)
    own = [e for e in body["evaluations"] if "records" in e]
    assert own and all(_first(r, "report") for e in own for r in e["records"])
    assert all(_first(e["table"]["curves"], "gap_curves") for e in own if e["table"].get("curves"))
    folder = client.app.state / body["folder"]
    outputs = {
        n: json.loads((folder / n).read_text())
        for n in ("report.json", "physics.json", "curves.json", "units.json")
    }
    server.check_applied(outputs["report.json"], outputs["physics.json"], outputs["curves.json"])
    assert server._applied_evaluations(outputs["units.json"], clip)
    newer = {"schema": "interaction-eval.physics-ib.v2", "schema_version": 2}
    column, modes = next(iter(outputs["physics.json"].items()))
    mode = next(iter(modes))
    with pytest.raises(
        SchemaError, match=f"physics.json: {column} {mode}: physics_ib data is schema version 2"
    ):
        server.check_applied(
            outputs["report.json"],
            {column: {mode: {**modes[mode], **newer}}},
            outputs["curves.json"],
        )
    with pytest.raises(SchemaError, match="gap_curves.json: gap_curves data is schema version 2"):
        server.check_applied(
            outputs["report.json"],
            outputs["physics.json"],
            {
                "status": "available",
                "curves": {"schema": "interaction-eval.gap-curves.v2", "schema_version": 2},
            },
        )
    units = json.loads(json.dumps(outputs["units.json"]))
    units[0]["records"][0].update(schema="interaction-eval.report.v2", schema_version=2)
    with pytest.raises(
        SchemaError, match="units.json: report records: report data is schema version 2"
    ):
        server._applied_evaluations(units, clip)
    # the whole request: the job's report is newer than this evaluator reads
    real = subprocess.run

    def newer_report(command: Any, *args: Any, **kwargs: Any) -> Any:
        done = real(command, *args, **kwargs)
        if "interactionbench.evaluation.applying" in command:
            report = Path(kwargs["cwd"]) / "report.json"
            records = json.loads(report.read_text())
            report.write_text(
                json.dumps(
                    [
                        {**r, "schema": "interaction-eval.report.v2", "schema_version": 2}
                        for r in records
                    ]
                )
            )
        return done

    before = _page_data(client)
    applied = client.app.state / "applied"
    kept = sorted(p.name for p in applied.rglob("*") if p.is_dir())
    monkeypatch.setattr(server.subprocess, "run", newer_report)
    status, error = client.post(f"/sets/{SET}/api/apply", {"clip": clip, "scenario": _handshake()})
    assert status == 400
    assert error["error"] == (
        "report.json: report data is schema version 2; this evaluator reads up to version 1"
    )
    assert sorted(p.name for p in applied.rglob("*") if p.is_dir()) == kept
    assert _page_data(client) == before


def test_a_consistent_but_malformed_output_is_left_out_not_fatal(
    tree: dict[str, Any], tmp_path: Path
):
    """Output bytes that match the record but are not what the page reads (a gap-curve file
    without candidates, a frame index that is a list) leave that result out with its reason."""
    from interactionbench.evaluation.artifacts import file_digest

    root = tmp_path / "malformed outputs"
    shutil.copytree(tree["first"], root / "good" / "pd")
    for name, path, content in (
        ("curves", "gap_curves.json", {"candidates": []}),
        ("index", "frames/frames.json", ["not", "an", "index"]),
    ):
        shutil.copytree(tree["second"], root / name / "pd")
        result = next((root / name / "pd" / "evaluations").glob(f"{SET}-*"))
        (result / path).write_text(json.dumps(content))
        _edit_record(
            result, lambda r, p=path, f=result: r["outputs"][p].update(sha256=file_digest(f / p))
        )
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        assert [i.entry.directory for i in page.items] == [root / "good" / "pd"]
        reasons = {x["run"]: x["reason"] for x in _demo(served)["left_out"]}
        assert reasons["malformed outputs: curves/pd"] == "gap_curves.json has no candidates"
        assert "malformed" in reasons["malformed outputs: index/pd"]
        assert served.get(f"/sets/{SET}/demo.js")[0] == 200
    finally:
        served.close()


def test_a_damaged_record_at_the_evaluated_identity_is_quarantined_and_redone(
    tree: dict[str, Any], tmp_path: Path
):
    root = tmp_path / "redo"
    shutil.copytree(tree["first"], root / "pd")
    folder = next((root / "pd" / "evaluations").glob(f"{SET}-*"))
    record = json.loads((folder / "evaluation.json").read_text())
    (folder / "evaluation.json").write_text(json.dumps({**record, "results": ["invalid"]}))
    again = evaluate(root / "pd", tree["config"])
    assert again.status == "completed" and again.reused is False
    assert again.record["replaced"]["reason"].startswith("the record is damaged")
    kept = list((root / "pd" / "evaluations" / ".quarantine").iterdir())
    assert any(p.name.endswith(".reason.txt") for p in kept) and len(kept) == 2


# ---- the page cache, single-file requests and the static site --------------------------------


def test_identical_page_reads_reuse_one_page_and_real_changes_rebuild_it(
    tree: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from interactionbench.evaluation import artifacts, webui

    root = tmp_path / "cache"
    shutil.copytree(tree["first"], root / "a" / "pd")
    shutil.copytree(tree["second"], root / "b" / "pd")
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    hashed: list[str] = []
    real_digest = artifacts.file_digest
    monkeypatch.setattr(
        artifacts, "file_digest", lambda path: hashed.append(path.name) or real_digest(path)
    )
    built: list[str] = []
    real_build = webui.build_page
    monkeypatch.setattr(
        webui, "build_page", lambda *a, **k: built.append(a[1]) or real_build(*a, **k)
    )
    try:
        first = app.page(SET)
        assert built == [SET] and hashed  # the first read hashes every output once
        hashed.clear()
        assert app.page(SET) is first and app.page(SET) is first
        assert built == [SET] and hashed == []  # unchanged outputs are not hashed again
        for name in ("config.js", "data.js", "demo.js", "index.html"):
            assert served.get(f"/sets/{SET}/{name}")[0] == 200
        assert built == [SET] and hashed == []
        # a real change rebuilds the page: a new interaction type
        status, _ = served.post(
            f"/sets/{SET}/api/types", {"name": "Fist bump", "based_on": "handshake"}
        )
        assert status == 200
        second = app.page(SET)
        assert second is not first and len(built) == 2 and app.page(SET) is second
        # an output changed after its evaluation: that Outcome leaves the set
        result = next((root / "b" / "pd" / "evaluations").glob(f"{SET}-*"))
        (result / "report.txt").write_text("edited")
        third = app.page(SET)
        assert third is not second and len(third.items) == 1
        assert third.items[0].entry.directory == root / "a" / "pd"
    finally:
        served.close()


def test_an_edited_record_rebuilds_the_page_even_with_the_same_id_and_time(
    tree: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The page fingerprint covers each evaluation's complete record: a record edited in place
    (same evaluation_id and finished_at) never leaves stale labels on the page, and a single file
    of the page is served only as the current record lists it, from inside its result."""
    from interactionbench.evaluation import artifacts, webui

    root = tmp_path / "edited"
    shutil.copytree(tree["first"], root / "pd")
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        result = page.items[0].folder
        clip = next(iter(page.clips))
        assert '"ib_fixture": "FIXTURE"' in _demo_text(served)
        _edit_record(result, lambda r: r["results"]["retargeter"].update(name="gmr"))
        edited = app.page(SET)
        assert edited is not page and edited.fingerprint != page.fingerprint
        assert edited.items[0].record["evaluation_id"] == page.items[0].record["evaluation_id"]
        assert edited.items[0].record["finished_at"] == page.items[0].record["finished_at"]
        text = _demo_text(served)
        assert '"ib_fixture": "GMR"' in text and '"ib_fixture": "FIXTURE"' not in text
        assert app.page(SET) is edited  # and an unchanged record reuses it
        # One frame request reads that frame only while the record is unchanged ...
        reads: list[str] = []
        real = webui.collect_set
        monkeypatch.setattr(webui, "collect_set", lambda *a: reads.append("set") or real(*a))
        assert served.get(f"/sets/{SET}/frames/{clip}/human/0002.jpg")[0] == 200
        assert reads == []
        # ... and a record edited behind the page is read again before a frame is served: a
        # frame whose bytes no longer match what the record lists is never served.
        name = "frames/human/0002.jpg"
        _edit_record(result, lambda r: r["outputs"][name].update(sha256="0" * 64))
        assert served.get(f"/sets/{SET}/frames/{clip}/human/0002.jpg")[0] == 404
        assert reads == ["set"]
        from interactionbench.evaluation.server import HTTPError

        with pytest.raises(HTTPError, match="left out: edited: pd .its files changed"):
            app.page(SET)  # the set's only result is left out, and the reason is given
        # a frame is always read inside its result folder, never through a name the URL makes
        assert served.get(f"/sets/{SET}/frames/{clip}/human/..%2f..%2fevaluation.json")[0] in (
            400,
            404,
        )
        assert artifacts.contained_file(result, "../evaluation.json") is None
    finally:
        served.close()


def _demo_text(client: Client) -> str:
    return client.get(f"/sets/{SET}/demo.js")[2].decode()


def test_a_frame_request_reads_only_that_frame(
    tree: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """30 frames a second must not mean 30 checks of the whole set: a frame (or replay) request
    uses the page last built and reads, hashes and checks only its own file."""
    from interactionbench.evaluation import artifacts, webui

    root = tmp_path / "frames"
    shutil.copytree(tree["first"], root / "pd")
    app = ResultsApp([root], state=tmp_path / "state")
    served = Client(app)
    try:
        page = app.page(SET)
        clip = next(iter(page.clips))
        counts = {"collect": 0, "verify": 0, "scan": 0}
        for name, module, attribute in (
            ("collect", webui, "collect"),
            ("verify", artifacts, "verify_outputs"),
            ("scan", artifacts, "scan_results"),
        ):
            real = getattr(module, attribute)

            def counted(*a: Any, _real: Any = real, _name: str = name, **k: Any) -> Any:
                counts[_name] += 1
                return _real(*a, **k)

            monkeypatch.setattr(module, attribute, counted)
        for k in range(31):
            status, kind, body = served.get(f"/sets/{SET}/frames/{clip}/human/{k:04d}.jpg?v=x")
            assert status == 200 and body[:2] == b"\xff\xd8"
        for asset in ("css/page.css", "js/00_core.js"):
            assert served.get(f"/sets/{SET}/{asset}")[0] == 200
        assert counts == {"collect": 0, "verify": 0, "scan": 0}
        # the frame itself is still checked against its evaluation record
        frame = page.frames[(clip, "human")]
        (frame[0].folder / frame[1] / "0003.jpg").write_bytes(b"\xff\xd8 edited")
        assert served.get(f"/sets/{SET}/frames/{clip}/human/0003.jpg")[0] == 409
        (frame[0].folder / frame[1] / "0004.jpg").unlink()
        assert served.get(f"/sets/{SET}/frames/{clip}/human/0004.jpg")[0] == 404
    finally:
        served.close()


def test_the_static_site_builder_checks_clips_through_this_set(
    client: Client, tree: dict[str, Any]
):
    from urllib.parse import urljoin

    clip = client.json("/api/sets")[0]["clips"][0]
    status, _, html = client.get(f"/sets/{SET}/site/builder.html")
    assert status == 200 and b'"../api/" + u.slice(5)' in html
    assert f'value="{clip}"'.encode() in html
    # the page's fetch("/api/validate") goes here, and that endpoint answers for this set
    endpoint = urljoin(f"/sets/{SET}/site/builder.html", "../api/" + "validate")
    assert endpoint == f"/sets/{SET}/api/validate"
    choices = {"interaction": "handshake", "pairs": [["right_wrist", "right_wrist"]]}
    status, body = client.post(endpoint, {"clip": clip, "choices": choices})
    assert status in (200, 400), body  # answered by the set (a 404 would be a missing route)
    assert status == 200 or "unknown endpoint" not in json.dumps(body)
    presets = client.get(f"/sets/{SET}/site/builder_presets.js")[2].decode()
    assert f'"clip": "{clip}"' in presets  # checked on the set's own clip


def test_every_file_and_link_of_the_static_site_is_served(client: Client, tree: dict[str, Any]):
    import re
    from urllib.parse import urljoin

    assert client.get(f"/sets/{SET}/site/")[0] == 200
    (folder,) = (client.app.state / "sites").glob(f"{SET}-*")
    listing = json.loads((folder / "site-files.json").read_text())
    assert {"index.html", "overview.html", "overview_data.js", "builder.html"} <= set(listing)
    for name in listing:
        status, _, body = client.get(f"/sets/{SET}/site/{name}")
        assert status == 200, name
    for page in ("index.html", "overview.html", "builder.html"):
        html = client.get(f"/sets/{SET}/site/{page}")[2].decode()
        for link in re.findall(r'(?:href|src)="([^"#:]+)"', html):
            if "${" in link:
                continue  # built by the page's script from its data
            target = urljoin(f"/sets/{SET}/site/{page}", link)
            assert client.get(target)[0] == 200, (page, link, target)
    assert client.get(f"/sets/{SET}/site/site-files.json")[0] == 404
    assert client.get(f"/sets/{SET}/site/%2e%2e/demo.js")[0] in (400, 404)


def test_nested_static_site_files_are_served_and_checked(tree: dict[str, Any], tmp_path: Path):
    """Exported sites may hold charts/ and videos/ folders: nested names the site lists are
    served; an unlisted or changed file is not."""
    root = tmp_path / "nested"
    shutil.copytree(tree["first"], root / "pd")
    state = tmp_path / "state"
    app = ResultsApp([root], state=state)
    try:
        assert app.handle("GET", f"/sets/{SET}/site/index.html", None).status == 200
    finally:
        app.close()
    (folder,) = (state / "sites").glob(f"{SET}-*")
    chart = folder / "charts" / "grouped_clip_x.png"
    chart.parent.mkdir()
    chart.write_bytes(b"\x89PNG chart")
    listing = json.loads((folder / "site-files.json").read_text())
    listing["charts/grouped_clip_x.png"] = (
        __import__("hashlib").sha256(b"\x89PNG chart").hexdigest()
    )
    (folder / "site-files.json").write_text(json.dumps(listing))
    (folder / "videos").mkdir()
    (folder / "videos" / "unlisted.mp4").write_bytes(b"x")
    app = ResultsApp([root], state=state)
    try:
        response = app.handle("GET", f"/sets/{SET}/site/charts/grouped_clip_x.png", None)
        assert response.status == 200 and response.content_type == "image/png"
        from interactionbench.evaluation.server import HTTPError

        with pytest.raises(HTTPError) as error:
            app.handle("GET", f"/sets/{SET}/site/videos/unlisted.mp4", None)
        assert error.value.status == 404
        chart.write_bytes(b"\x89PNG changed")
        with pytest.raises(HTTPError) as error:
            app.handle("GET", f"/sets/{SET}/site/charts/grouped_clip_x.png", None)
        assert error.value.status == 409
    finally:
        app.close()


def _overview(client: Client) -> dict[str, Any]:
    text = client.get(f"/sets/{SET}/site/overview_data.js")[2].decode()
    return json.loads(text.removeprefix("window.OVERVIEW = ").rstrip().rstrip(";"))


def test_the_overview_shows_the_sets_own_methods_and_controllers(client: Client):
    data = _overview(client)
    assert data["methods"] == ["ib_fixture"] and "gmr" not in data["display"].keys() - {"gmr"}
    assert data["physics_label"].startswith("Physics runs") and "root not pinned" in data["pd_note"]
    (clip,) = data["clips"]
    methods = data["clips"][clip]["methods"]
    assert set(methods) == {"ib_fixture"}  # no empty legacy gmr / omni columns
    fixture = methods["ib_fixture"]
    assert (
        fixture["kinematic"]["scored"] is True
        and fixture["display"] == data["display"]["ib_fixture"]
    )
    runs = fixture["physics"]
    assert len(runs) == 3 and {r["controller"] for r in runs} == {"pd"}
    assert all(r["status"] == "available" and "frames observed" in r["detail"] for r in runs)
    assert sum("run pd (" in r["label"] for r in runs) == 2  # same run ID, told apart
    series = data["clips"][clip]["series"]
    assert set(series["physics"]) == {r["id"] for r in runs}
    short = next(r for r in runs if "short" in r["label"])
    curve = series["physics"][short["id"]]["gap_cm"]
    assert curve[-1] is None and curve[0] is not None  # unobserved frames stay empty
    rows = data["clips"][clip]["grouped"]["rows"]
    assert {r["group"] for r in rows} == {"kinematic", "physics"}
    assert {r["variant"] for r in rows if r["group"] == "kinematic"} == {"ib_fixture"}
    assert {r["variant"] for r in rows if r["group"] == "physics"} == {r["id"] for r in runs}
    assert data["live"]["links"] and "--viewer" in data["live"]["note"]


def test_the_live_view_note_names_a_command_that_runs():
    """The overview's live-view note gives the `run` options the command line accepts
    (`--run-id ID --viewer NAME --registry FILE`), with a registry and viewer that exist in a
    source checkout."""
    import shlex
    import tomllib

    from interactionbench.cli import _parser
    from interactionbench.evaluation.static_site import LIVE_COMMAND, LIVE_NOTE

    assert f"`{LIVE_COMMAND}`" in LIVE_NOTE
    words = shlex.split(LIVE_COMMAND)
    assert words[:2] == ["interactionbench", "run"]
    args = _parser().parse_args(words[1:])
    assert args.run_id == "RUN_ID" and args.setup == Path("SETUP")
    assert args.viewer == "godot" and args.registry is not None
    registry = Path(__file__).resolve().parents[1] / args.registry
    assert args.viewer in tomllib.loads(registry.read_text())["viewers"]


OVERVIEW_DOM = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.split('<script>').pop().split('</script>')[0];
const els = {};
const el = (id) => els[id] || (els[id] = { id, innerHTML: '', hidden: false, textContent: '',
  classList: { toggle() {} }, querySelectorAll: () => [], querySelector: () => ({ insertAdjacentHTML(_, h) { els[id].innerHTML += h; } }),
  set onclick(f) {}, set onchange(f) {} });
const document = { getElementById: el };
const sb = { document, window: { OVERVIEW: JSON.parse(fs.readFileSync(process.argv[3], 'utf8')) }, location: { hash: '' }, console, Object, JSON, Math, String, Number, Array, Set, parseFloat, isFinite, NaN };
sb.window.window = sb.window;
vm.createContext(sb);
vm.runInContext('const window = this.window;\n' + script.replace('const D = window.OVERVIEW', 'const D = window.OVERVIEW') + '\nshow("det");', sb);
const shown = { legend: els.legend.innerHTML, over: els.v_over.innerHTML, det: els.v_det.innerHTML };
vm.runInContext('show("live");', sb);
console.log(JSON.stringify({ ...shown, live: els.v_live.innerHTML, tab: el('t_live').textContent }));
"""  # noqa: E501 (embedded JavaScript kept on long lines)


def _render_overview(tmp_path: Path, data: dict[str, Any]) -> dict[str, str]:
    from evalkit.resources import WEB_DIR

    (tmp_path / "overview.json").write_text(json.dumps(data))
    (tmp_path / "dom.js").write_text(OVERVIEW_DOM)
    done = subprocess.run(
        ["node", str(tmp_path / "dom.js"), str(WEB_DIR / "overview.html"),
         str(tmp_path / "overview.json")],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout))


@needs_node
def test_the_overview_page_renders_the_sets_methods(client: Client, tmp_path: Path):
    data = _overview(client)
    label = data["display"]["ib_fixture"]
    shown = _render_overview(tmp_path, data)
    assert label in shown["legend"] and "OmniRetarget" not in shown["legend"]
    assert "GMR" not in shown["over"] and "OmniRetarget" not in shown["over"]
    assert label in shown["over"] and "Physics runs" in shown["over"]
    assert "run pd" in shown["over"]  # every physics run of the method is listed
    assert "(dotted)" in shown["det"] and "Key metrics" in shown["det"]
    assert (
        "physics hand gap" not in shown["det"].lower() or "hand gap in the window" in shown["det"]
    )
    assert "PD runs have no curve here" not in shown["det"]
    # the set's Live tab is the working note (the legacy tab says it is not connected)
    from interactionbench.evaluation.static_site import LIVE_COMMAND

    assert shown["tab"] == "Live and saved runs" and "not connected" not in shown["tab"]
    assert LIVE_COMMAND in shown["live"] and "NOT CONNECTED" not in shown["live"]


@needs_node
def test_the_legacy_overview_keeps_its_columns_and_adds_other_methods(tmp_path: Path):
    from evalkit.overview_site import build_overview

    manifest = {
        "clips": {
            "377": {
                "fps": 30.0, "frames": 3, "human": {"gap_cm": [1, 2, 3], "contact": [0, 1, 0]},
                "runs": [
                    {"id": f"{m}/kinematic", "method": m, "stage": "kinematic", "n_frames": 3,
                     "frames": {"gap_cm": [1, 2, 3]}}
                    for m in ("gmr", "holo")
                ],
            }
        }
    }  # fmt: skip
    path = build_overview(manifest, tmp_path, None, str(tmp_path), None, None, None, print)
    data = json.loads(path.read_text().removeprefix("window.OVERVIEW = ").rstrip(";\n"))
    assert (
        data["methods"] == ["gmr", "omni", "holo"] and data["physics_label"] == "PD (root pinned)"
    )
    clip = data["clips"]["377"]
    assert clip["methods"]["gmr"]["kinematic"]["scored"] is True
    assert clip["methods"]["omni"]["kinematic"]["scored"] is False  # legacy: said, not hidden
    assert clip["methods"]["holo"]["kinematic"]["scored"] is True
    assert "physics" not in clip["methods"]["gmr"]
    shown = _render_overview(tmp_path, data)
    assert "holo" in shown["legend"] and "PD run present" not in shown["over"]
    assert "files not checked" in shown["over"]
    # an inherited prototype control, kept as the evaluator ships it: the legacy Live tab
    assert "NOT CONNECTED" in shown["live"] and "Live and saved runs" not in shown["tab"]
