"""`interactionbench results`: a local HTTP server for saved Outcomes and their evaluations.

It catalogs the Outcomes below the configured run folders (`--runs`, repeatable), serves the
evaluator's pages for them and answers bounded JSON requests. Nothing about a run is written to
build a listing; derived files (saved replays, applied reports, static sites, your interaction
types, the diagnostics log) go into the server's state folder.

Pages
  /                                   the run catalogue: runs, evaluations, replays, evaluation sets
  /sets/NAME/                         the evaluator's four-tab page (Library, Rules, Viewer,
                                      Results)
                                      for the evaluation set NAME, with its 3D viewer at
                                      /sets/NAME/viewer3d/, rendered frames at /sets/NAME/frames/,
                                      the scenario builder at /sets/NAME/builder.html and the static
                                      results site (manifest viewer, overview) at /sets/NAME/site/
Read-only JSON
  GET /api/runs, /api/runs/RUN, /api/runs/RUN/evaluations/EVAL, /api/sets, /api/configs,
      /api/jobs, /api/jobs/JOB, /api/health
Files
  GET /api/runs/RUN/replay.json (+ /api/runs/RUN/replay.assets/NAME): the saved replay
  GET /api/runs/RUN/evaluations/EVAL/files/NAME: a file the evaluation record lists
Mutations (JSON body, same-origin only)
  POST /api/evaluate {"run", "config", "force"}: evaluate an Outcome with a configured
       evaluation config (`--evaluation-config`), in a background job
  POST /sets/NAME/api/validate {"clip", "choices" | "scenario"}: check a scenario (the builder's
       choices or the Rules tab's scenario document) on the clip's human reference
  POST /sets/NAME/api/apply {"clip", "choices" | "scenario"}: compute every evaluation of the
       clip again with that scenario (`applying`): kinematic reports, the physics of each run
       read again from its Outcome, and the per-frame curves
  GET/POST /sets/NAME/api/types: list or add your interaction types

Security: the server binds 127.0.0.1 only and checks the Host header of every request (against
DNS rebinding). Every POST needs `Content-Type: application/json`, a body of at most 10 kB and an
`Origin` equal to the server's own. Every path component is matched against a fixed pattern (opaque
IDs, set names, file names an evaluation record lists); nothing in a URL is used as a file path,
links are never followed, and every file served is checked to resolve inside its result folder.
No request runs a shell or a command it names. Errors reach the browser as a short message
without stack traces or local paths; the full error goes to `logs/server.log` in the state folder
under the diagnostic ID the browser shows.
"""

import datetime
import hashlib
import json
import logging
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar, cast
from urllib.parse import quote, unquote, urlsplit

from ..api import InteractionBenchError
from ..files import read_bytes
from . import artifacts
from .catalog import Catalog, Entry
from .config import NAME, EvaluationConfig, load_evaluation_config
from .engine import untyped
from .redact import redact, redact_text

_T = TypeVar("_T")
HOST = "127.0.0.1"
MAX_BODY = 10_000
APPLY_TIMEOUT_S = 120.0
VALIDATE_TIMEOUT_S = 20.0
RUN = re.compile(r"r[0-9a-f]{24}")
EVALUATION = re.compile(r"e[0-9a-f]{24}")
REPLAY = re.compile(r"[kp][0-9a-f]{24}")
FRAME = re.compile(r"(\d{4,6})\.jpg")
CLIP = NAME
WEB_FILES = ("results.html", "results.js", "results.css", "discovery.js")
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".wasm": "application/wasm",
    ".pck": "application/octet-stream",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".npz": "application/octet-stream",
    ".yaml": "text/plain; charset=utf-8",
    ".mp4": "video/mp4",
    ".ico": "image/x-icon",
}


class HTTPError(Exception):
    """A request the server answers with `status` and a safe `message`."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Response:
    status: int
    body: bytes
    content_type: str
    headers: dict[str, str] = field(default_factory=dict)


def json_response(value: Any, status: int = 200) -> Response:
    body = json.dumps(value, allow_nan=False).encode()
    return Response(status, body, "application/json", {"Cache-Control": "no-store"})


def default_state() -> Path:
    from ..viewer_project import cache_root

    return cache_root() / "results"


# ---- background evaluation jobs ----------------------------------------------------------------


@dataclass
class Job:
    job_id: str
    run_key: str
    config: str
    force: bool
    status: str = "queued"
    created_at: str = ""
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    diagnostic: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "job": self.job_id,
            "run": self.run_key,
            "config": self.config,
            "force": self.force,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "diagnostic": self.diagnostic,
        }


class Jobs:
    """One worker thread evaluating queued requests in order. An identical request that is
    already queued or running is not queued twice; the evaluation itself is idempotent, so a
    repeated request reuses the completed result."""

    def __init__(self, work: Callable[[Job], dict[str, Any]], log: logging.Logger):
        self._work = work
        self._log = log
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="evaluations", daemon=True)
        self._thread.start()

    def submit(self, run_key: str, config: str, force: bool) -> Job:
        with self._lock:
            for job in self._jobs.values():
                if (job.run_key, job.config, job.force) == (run_key, config, force) and (
                    job.status in ("queued", "running")
                ):
                    return job
            job = Job(uuid.uuid4().hex[:16], run_key, config, force, created_at=_now())
            self._jobs[job.job_id] = job
        self._queue.put(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                job.status = "running"
            try:
                result = self._work(job)
                with self._lock:
                    job.status, job.result = "finished", result
            except Exception as error:  # noqa: BLE001 - recorded on the job and in the log
                diagnostic = uuid.uuid4().hex[:12]
                self._log.error(
                    "job %s diagnostic %s\n%s",
                    job.job_id,
                    diagnostic,
                    "".join(traceback.format_exception(error)),
                )
                with self._lock:
                    job.status = "error"
                    job.error = _safe_message(error)
                    job.diagnostic = diagnostic
            with self._lock:
                job.finished_at = _now()

    def stop(self) -> None:
        self._queue.put(None)


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def check_applied(records: Any, physics: Any, curves: Any) -> None:
    """The versions of what an Apply job wrote (`applying.py`): its report records with their
    physics blocks, each physics block shown on the page and its combined curves. A document of
    another schema or a newer version is refused (`evalkit.schemas.SchemaError`)."""
    from evalkit.schemas import check, check_records

    check_records(records, "report.json")
    if not isinstance(physics, dict) or not all(isinstance(v, dict) for v in physics.values()):
        raise ValueError("physics.json: expected physics blocks by column and mode")
    for column, per_mode in physics.items():
        for mode, block in per_mode.items():
            check(block, "physics_ib", f"physics.json: {column} {mode}")
    if not isinstance(curves, dict):
        raise ValueError("curves.json: expected an object")
    if curves.get("status") == "available":
        check(curves.get("curves"), "gap_curves", "gap_curves.json")


def _safe_message(error: BaseException) -> str:
    text = str(error) if isinstance(error, InteractionBenchError | ValueError) else ""
    text = redact_text(text.splitlines()[0] if text else "")[:400]
    return text or f"internal error ({type(error).__name__})"


# ---- the application ---------------------------------------------------------------------------


class ResultsApp:
    """Everything the server answers, independent of the HTTP plumbing (and testable without it)."""

    def __init__(
        self,
        roots: Iterable[Path],
        *,
        state: Path | None = None,
        evaluation_configs: Iterable[Path] = (),
        web_viewer: Path | None = None,
        max_depth: int | None = None,
    ):
        from .catalog import DEFAULT_MAX_DEPTH
        from .errors import require_evaluator
        from .web_runtime import find_web_viewer

        # The pages are the evaluator's: without its extra the server would answer every page with
        # an error, so it refuses to start and says what to install. Showing saved evaluations
        # needs the core only; evaluating (a configured evaluation config) needs the simulator.
        configs = list(evaluation_configs)
        require_evaluator(simulation=bool(configs))

        self.catalog = Catalog(roots, max_depth or DEFAULT_MAX_DEPTH)
        self.state = Path(state).expanduser().resolve() if state is not None else default_state()
        for root in self.catalog.roots:
            if self.state.is_relative_to(root.path):
                raise InteractionBenchError(
                    "The state folder must not be inside a run folder (it would hold derived files "
                    "among your runs); choose another --state"
                )
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "logs").mkdir(exist_ok=True)
        self.user_dir = self.state / "user"
        self.user_dir.mkdir(exist_ok=True)
        self.log = logging.getLogger(f"interactionbench.results.{id(self)}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        handler = logging.FileHandler(self.state / "logs" / "server.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(handler)
        self.configs: dict[str, EvaluationConfig] = {}
        for path in configs:
            config = load_evaluation_config(Path(path))
            if config.name in self.configs:
                raise InteractionBenchError(f"Two evaluation configs are named {config.name!r}")
            self.configs[config.name] = config
        self.web_viewer, self.viewer_note = find_web_viewer(web_viewer)
        self.redact_roots = (
            *(root.path for root in self.catalog.roots),
            self.state,
            *(c.source.parent for c in self.configs.values() if c.source is not None),
        )
        self._pages: dict[str, Any] = {}
        self._runtime_checked: tuple[Any, dict[str, Any] | None] | None = None
        self._pages_lock = threading.Lock()
        self._site_lock = threading.Lock()
        self._sites: dict[Path, dict[str, str]] = {}
        self._apply_lock = threading.Lock()
        self._types_lock = threading.Lock()
        self.jobs = Jobs(self._evaluate, self.log)

    def close(self) -> None:
        self.jobs.stop()
        for handler in list(self.log.handlers):
            handler.close()
            self.log.removeHandler(handler)

    # -- helpers --
    def public(self, value: _T) -> _T:
        """`value` with local folders redacted (see `redact`)."""
        return cast(_T, redact(value, self.redact_roots))

    def _entry(self, key: str) -> Entry:
        if not RUN.fullmatch(key):
            raise HTTPError(404, "unknown run")
        entry = self.catalog.entry(key)
        if entry is None:
            raise HTTPError(404, "unknown run")
        return entry

    def _run_row(self, entry: Entry) -> dict[str, Any]:
        summary = self.catalog.summary(entry)
        evaluations = self.catalog.evaluations(entry)
        return {
            "run": entry.run_key,
            "root": entry.root.label,
            "folder": entry.relative,
            "summary": summary,
            "evaluations": evaluations,
            "replay": _replay_status(summary),
        }

    # -- routes --
    def runs(self) -> dict[str, Any]:
        rows = [self._run_row(entry) for entry in self.catalog.entries()]
        return self.public(
            {
                "roots": [{"label": r.label, "index": r.index} for r in self.catalog.roots],
                "runs": rows,
                "truncated": self.catalog.truncated,
                "rejected": self.catalog.rejected,
                "max_depth": self.catalog.max_depth,
                "configs": sorted(self.configs),
                "web_viewer": {
                    "available": self.web_viewer is not None,
                    "note": self.viewer_note,
                },
            }
        )

    def run(self, key: str) -> dict[str, Any]:
        return self.public(self._run_row(self._entry(key)))

    def evaluation(self, run_key: str, key: str) -> dict[str, Any]:
        entry = self._entry(run_key)
        if not EVALUATION.fullmatch(key):
            raise HTTPError(404, "unknown evaluation")
        found = self.catalog.find_evaluation(entry, key)
        if found is None:
            raise HTTPError(404, "unknown evaluation")
        folder, record, damage = found
        if record is None:
            return self.public(
                {
                    "evaluation_key": key,
                    "status": "invalid",
                    "valid": False,
                    "problems": damage,
                    "reason": "the evaluation record is damaged: " + "; ".join(damage),
                }
            )
        problems = (
            self.catalog.verifier.problems(folder, record)
            if record.get("status") == "completed"
            else []
        )
        shown = {k: v for k, v in record.items() if k not in ("identity",)}
        shown["valid"] = not problems
        shown["problems"] = problems
        shown["identity"] = {
            "evaluator": (record.get("identity") or {}).get("evaluator"),
            "inputs": (record.get("identity") or {}).get("inputs"),
            "config": (record.get("identity") or {}).get("config"),
        }
        return self.public(shown)

    def _evaluation(self, entry: Entry, key: str) -> tuple[Path, dict[str, Any]]:
        if not EVALUATION.fullmatch(key):
            raise HTTPError(404, "unknown evaluation")
        found = self.catalog.evaluation_folder(entry, key)
        if found is None:
            raise HTTPError(404, "unknown evaluation")
        return found

    def evaluation_file(self, run_key: str, key: str, name: str) -> Response:
        entry = self._entry(run_key)
        folder, record = self._evaluation(entry, key)
        outputs = record.get("outputs") or {}
        if name not in outputs or not artifacts.safe_relative(name):
            raise HTTPError(404, "the evaluation lists no such file")
        path = artifacts.contained_file(folder, name)
        if path is None:
            raise HTTPError(404, "the file is missing")
        data = read_bytes(path)
        expected = (outputs.get(name) or {}).get("sha256")
        if hashlib.sha256(data).hexdigest() != expected:
            raise HTTPError(409, "the file changed after the evaluation; re-evaluate the run")
        return _file_response(name, data, download=True)

    def replay(self, run_key: str, asset: str | None = None) -> Response:
        from ..handoff import saved_replay

        entry = self._entry(run_key)
        summary = self.catalog.summary(entry)
        status = _replay_status(summary)
        if status["status"] != "available":
            raise HTTPError(409, f"no saved replay: {status['reason']}")
        cache = self.state / "replays" / entry.run_key
        try:
            path = saved_replay(entry.directory, cache=cache)
        except InteractionBenchError as error:
            raise HTTPError(409, f"no saved replay: {_safe_message(error)}") from error
        if asset is None:
            return _file_response("replay.json", read_bytes(path))
        parts = asset.split("/")
        if not artifacts.safe_relative(asset) or len(parts) > 4:
            raise HTTPError(404, "no such asset")
        found = artifacts.contained_file(path.parent / "replay.assets", asset)
        if found is None:
            raise HTTPError(404, "no such asset")
        return _file_response(found.name, read_bytes(found))

    def sets(self) -> list[dict[str, Any]]:
        from .webui import evaluation_sets

        return self.public(evaluation_sets(self.catalog))

    def configs_list(self) -> list[dict[str, Any]]:
        return self.public(
            [
                {
                    "name": name,
                    "file": c.source.name if c.source else None,
                    "document": c.document(),
                }
                for name, c in sorted(self.configs.items())
            ]
        )

    # -- evaluation jobs --
    def submit(self, payload: Any) -> dict[str, Any]:
        body = _object(payload, {"run", "config"}, {"force"})
        run_key, name, force = body["run"], body["config"], body.get("force", False)
        if not isinstance(run_key, str) or not isinstance(name, str) or not isinstance(force, bool):
            raise HTTPError(400, "run and config must be strings, force true or false")
        self._entry(run_key)
        if name not in self.configs:
            raise HTTPError(
                400, f"unknown evaluation config {name!r}; the server has {sorted(self.configs)}"
            )
        return self.jobs.submit(run_key, name, force).public()

    def _evaluate(self, job: Job) -> dict[str, Any]:
        from .service import evaluate

        entry = self.catalog.entry(job.run_key)
        if entry is None:
            raise InteractionBenchError("the run is no longer in the run folders")
        result = evaluate(entry.directory, self.configs[job.config], force=job.force)
        summary = result.summary()
        summary.pop("directory", None)
        return self.public(summary)

    def job(self, job_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{16}", job_id):
            raise HTTPError(404, "unknown job")
        found = self.jobs.get(job_id)
        if found is None:
            raise HTTPError(404, "unknown job")
        return found.public()

    # -- evaluation set pages --
    def page(self, name: str) -> Any:
        """The page of an evaluation set, rebuilt only when its evaluations or the library
        changed. The check reads the records and the file-system signatures of their outputs;
        outputs are hashed again only when a signature changed (`artifacts.OutputVerifier`)."""
        from evalkit.library import library_data

        from .webui import build_page, collect_set, page_fingerprint

        if not NAME.fullmatch(name):
            raise HTTPError(404, "unknown evaluation set")
        items, left_out = collect_set(self.catalog, name)
        if not items:
            with self._pages_lock:
                self._pages.pop(name, None)
            why = "; ".join(f"{x['run']} ({x['reason']})" for x in left_out[:3])
            raise HTTPError(
                404,
                f"no completed evaluations named {name}" + (f"; left out: {why}" if why else ""),
            )
        with self._types_lock:
            library = library_data(user_dir=self.user_dir)
        stamp = page_fingerprint(items, library, left_out)
        with self._pages_lock:
            cached = self._pages.get(name)
            if cached is not None and cached.fingerprint == stamp:
                return cached
        page = build_page(
            self.catalog,
            name,
            self.user_dir,
            web_viewer=self.web_viewer is not None,
            viewer_note=self.viewer_note,
            roots=self.redact_roots,
            items=items,
            library=library,
            left_out=left_out,
        )
        with self._pages_lock:
            self._pages[name] = page
        return page

    def current_page(self, name: str) -> Any:
        """The page a file request below it belongs to: the page last built (the page itself and
        its scripts refresh it), so a request for one frame or replay file reads only that file
        (`_output`) instead of checking the whole set again."""
        if not NAME.fullmatch(name):
            raise HTTPError(404, "unknown evaluation set")
        with self._pages_lock:
            cached = self._pages.get(name)
        return cached if cached is not None else self.page(name)

    def _output(self, item: Any, name: str) -> bytes:
        """The bytes of one output file of an evaluation the page uses, read once and checked
        against the SHA-256 its record lists; the file must be a regular file reached without
        links inside the result."""
        entry = (item.record.get("outputs") or {}).get(name)
        if not isinstance(entry, dict) or not artifacts.safe_relative(name):
            raise HTTPError(404, "the evaluation lists no such file")
        if not self.catalog.valid(item.entry):
            raise HTTPError(404, "the run is no longer readable")
        path = artifacts.contained_file(item.folder, name)
        if path is None:
            raise HTTPError(404, "the file is missing")
        data = read_bytes(path)
        if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            raise HTTPError(409, "the file changed after the evaluation; re-evaluate the run")
        return data

    def set_file(self, name: str, rest: str) -> Response:
        from .webui import page_asset, page_index

        parts = rest.split("/")
        if parts[0] in ("frames", "viewer3d", "css", "js"):
            # One file of the page: no check of the whole set (see `current_page`).
            page = self.current_page(name)
            if parts[0] == "frames" and len(parts) == 4:
                return self.frame(page, parts[1], parts[2], parts[3])
            if parts[0] == "viewer3d":
                return self.viewer3d(page, "/".join(parts[1:]))
            asset = page_asset(rest)
            if asset is None:
                raise HTTPError(404, "not found")
            return Response(200, asset, TYPES.get(Path(rest).suffix, "application/octet-stream"))
        if rest in ("research-help.js", "research-help.css"):
            asset = page_asset("js/15_help.js" if rest.endswith(".js") else "css/help.css")
            assert asset is not None
            return Response(200, asset, TYPES[Path(rest).suffix])
        if rest == "discovery.js":
            return _resource_response("discovery.js")
        page = self.page(name)
        if rest == "api/revision":
            return json_response({"fingerprint": page.fingerprint})
        if rest == "api/snapshot":
            return json_response(page.snapshot)
        if rest in ("", "index.html"):
            return Response(200, page_index().encode(), TYPES[".html"])
        if rest in page.scripts:
            return Response(
                200, page.scripts[rest].encode(), TYPES[".js"], {"Cache-Control": "no-store"}
            )
        if rest == "builder.html":
            return self.builder(page)
        if rest in ("builder_core.js",):
            from evalkit.resources import WEB_DIR

            return Response(200, (WEB_DIR / rest).read_bytes(), TYPES[".js"])
        if rest == "builder_spec.js":
            from evalkit.resources import SCENARIOS_DIR

            spec = (SCENARIOS_DIR / "builder_spec.json").read_text(encoding="utf-8")
            return Response(200, f"window.BUILDER_SPEC = {spec};\n".encode(), TYPES[".js"])
        if rest == "builder_presets.js":
            presets = self.builder_presets(page)
            text = "window.BUILDER_PRESETS = " + json.dumps(presets, allow_nan=False) + ";\n"
            return Response(200, text.encode(), TYPES[".js"])
        if parts[0] == "site":
            return self.site(page, "/".join(parts[1:]))
        raise HTTPError(404, "not found")

    def _fresh(self, page: Any, item: Any) -> Any:
        """The page to serve a file of `item` from: `page` while the item's record file is the
        one the page read, else the page built again (its record changed: its labels, blocks or
        listed outputs may differ, so nothing is served from the stale copy)."""
        from .webui import record_unchanged

        return page if record_unchanged(item) else self.page(page.name)

    def frame(self, page: Any, clip: str, run: str, name: str) -> Response:
        match = FRAME.fullmatch(name)
        found = page.frames.get((clip, run))
        if found is not None:
            page = self._fresh(page, found[0])
            found = page.frames.get((clip, run))
        if match is None or found is None:
            raise HTTPError(404, "no such frame")
        item, prefix = found
        data = self._output(item, f"{prefix}/{name}")
        # The evaluation that made a frame is immutable: a new evaluation is a new page with new
        # frame URLs only when the set changes, so the browser may keep frames for an hour.
        return Response(200, data, TYPES[".jpg"], {"Cache-Control": "max-age=3600"})

    def viewer3d(self, page: Any, rest: str) -> Response:
        if rest.startswith("data/"):
            return self.viewer_data(page, rest[len("data/") :])
        if self.web_viewer is None:
            raise HTTPError(404, f"the 3D viewer is not built: {self.viewer_note}")
        name = rest or "index.html"
        manifest = self._runtime_manifest()
        if manifest is None:
            raise HTTPError(503, "the browser viewer build changed; build it again")
        if name not in manifest["files"]:
            raise HTTPError(404, "not part of the viewer build")
        path = artifacts.contained_file(self.web_viewer, name)
        if path is None:
            raise HTTPError(404, "not part of the viewer build")
        # The build's own hashes are the validators: a page with several 3D panes downloads the
        # WebAssembly module once and revalidates it for the others.
        headers = {"Cache-Control": "no-cache", "ETag": f'"{manifest["files"][name]}"'}
        return Response(
            200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"), headers
        )

    def viewer_data(self, page: Any, name: str) -> Response:
        """`data/NAME.json` (a replay), `data/NAME.glb` (its model's meshes) and
        `data/NAME.assets/FILE` (a verified asset of the replay's saved scene) for the browser
        viewer, each one an output of the evaluation that made the replay."""
        headers = {"Cache-Control": "no-store"}
        stem, dot, rest = name.partition(".")
        if stem in page.replays:
            page = self._fresh(page, page.replays[stem][0])
        if not REPLAY.fullmatch(stem) or not dot or stem not in page.replays:
            raise HTTPError(404, "no such replay")
        if rest == "measure.json":
            item, _ = page.replays[stem]
            measure = (item.results.get("viewer") or {}).get("measure") or {}
            if measure.get("status") != "available":
                raise HTTPError(404, "this evaluation has no supported hand measurement points")
            return Response(200, self._output(item, "viewer/measure.json"), TYPES[".json"], headers)
        if rest == "json":
            item, output = page.replays[stem]
            return Response(200, self._output(item, output), TYPES[".json"], headers)
        if rest == "glb":
            if stem not in page.meshes:
                # The replay exists but its model has no meshes: the viewer draws markers.
                return Response(204, b"", "text/plain", headers)
            item, output = page.meshes[stem]
            return Response(200, self._output(item, output), TYPES[".glb"], headers)
        if rest.startswith("assets/") and stem in page.assets:
            item, folder = page.assets[stem]
            file = rest[len("assets/") :]
            if not artifacts.safe_relative(file) or len(file.split("/")) > 8:
                raise HTTPError(404, "no such scene asset")
            data = self._output(item, f"{folder}/{file}")
            kind = TYPES.get(Path(file).suffix.lower(), "application/octet-stream")
            return Response(200, data, kind, headers)
        raise HTTPError(404, "no such replay")

    def _runtime_manifest(self) -> dict[str, Any] | None:
        """The verified manifest of the browser viewer build. It is verified again (every file
        hashed) only when a file's size or modification time changed since the last check."""
        from .web_runtime import verify_runtime

        assert self.web_viewer is not None
        stamps = []
        for path in sorted(self.web_viewer.iterdir()):
            try:
                info = path.lstat()
            except OSError:
                continue
            stamps.append((path.name, info.st_size, info.st_mtime_ns, info.st_mode))
        key = tuple(stamps)
        with self._pages_lock:
            cached = self._runtime_checked
        if cached is not None and cached[0] == key:
            return cached[1]
        manifest = verify_runtime(self.web_viewer, required=False)
        with self._pages_lock:
            self._runtime_checked = (key, manifest)
        return manifest

    # -- scenario builder, validate and apply --
    def builder(self, page: Any) -> Response:
        from evalkit.resources import WEB_DIR

        html = (WEB_DIR / "builder.html").read_text(encoding="utf-8")
        return Response(
            200,
            _evaluation_navigation(_builder_html(html, page, "api/"), page.name).encode(),
            TYPES[".html"],
        )

    def _clip_npz(self, page: Any, clip: str) -> list[tuple[str, Path, Path]]:
        """[(column, common npz, evaluation folder)] of a clip of the page."""
        from .webui import _columns

        if not CLIP.fullmatch(clip) or clip not in page.clips:
            raise HTTPError(400, f"clip {clip!r} has no evaluation in this set")
        columns = _columns(page.items)
        chosen: dict[str, tuple[str, Path, Path]] = {}
        for item in sorted(
            page.clips[clip], key=lambda i: str(i.record.get("finished_at")), reverse=True
        ):
            column = columns[item.key]
            if column in chosen:
                continue
            npz = artifacts.contained_file(item.folder, f"common/{item.clip}_{item.method}.npz")
            if npz is not None:
                chosen[column] = (column, npz, item.folder)
        if not chosen:
            raise HTTPError(409, f"clip {clip} has no converted clip in its evaluations")
        return [chosen[c] for c in sorted(chosen)]

    def builder_presets(self, page: Any) -> dict[str, Any]:
        from evalkit.cli_util import to_jsonable
        from evalkit.scenario_check import check_clip

        out: dict[str, Any] = {}
        for clip, items in page.clips.items():
            kind = str(items[0].results.get("scenario"))
            if kind in out:
                continue
            try:
                _, npz, folder = self._clip_npz(page, clip)[0]
                scenario = folder / "inputs" / "scenario.yaml"
                r = check_clip(clip, npz, None, scenario=str(scenario))
            except (HTTPError, OSError, ValueError, KeyError):
                continue
            s = r["success"]
            out[kind] = untyped(to_jsonable)(
                {
                    "clip": clip,
                    "scenario": r["scenario"],
                    "tuned": r["tuned"],
                    "n_frames": r["n_frames"],
                    "fps": r["fps"],
                    "windows": r.get("windows", []),
                    "trigger": r["trigger"],
                    "flags": r["flags"],
                    "success": {
                        k: s.get(k)
                        for k in (
                            "type",
                            "success",
                            "longest_run_frames",
                            "dist_m",
                            "min_frames",
                            "share_of_window",
                            "n_window_frames",
                            "n_frames_under_threshold",
                            "required_window_frames",
                            "observed_window_share",
                        )
                        if k in s
                    },
                    "sanity_human": r.get("sanity_human"),
                    "source": "the evaluated scenario on the HUMAN reference of the clip; not "
                    "your edited values",
                }
            )
        return self.public(out)

    def _scenario_request(self, page: Any, payload: Any) -> tuple[str, dict[str, Any], str, str]:
        """(clip, scenario document, its YAML, the sentence) of a validate or apply request: the
        scenario builder's `choices`, or the Rules tab's `scenario` document. The scenario is
        named after the interaction type the clip was evaluated as (a builder rule for that type,
        or any Rules scenario), so its report and curves are that type's."""
        import yaml

        from evalkit.scenarios.builder import scenario_yaml, sentence

        from .applying import scenario_document, scenario_sentence, scenario_text

        body = _object(payload, {"clip"}, {"choices", "scenario", "thresholds"})
        if ("choices" in body) == ("scenario" in body):
            raise HTTPError(
                400, "give the scenario as `choices` (scenario builder) or `scenario` (Rules tab)"
            )
        clip = str(body["clip"])
        self._clip_npz(page, clip)
        kind = self._clip_scenario(page, clip)
        try:
            if "choices" in body:
                text = scenario_yaml(body["choices"])
                document = yaml.safe_load(text)
                words = sentence(body["choices"])
                if isinstance(body["choices"], dict) and body["choices"].get("interaction") == kind:
                    document["name"] = kind
                    text = scenario_text(document, f"Scenario builder rule for {kind}")
            else:
                document = scenario_document(body["scenario"], kind)
                text = scenario_text(document, f"Rules tab scenario for {kind}")
                words = scenario_sentence(document)
        except ValueError as error:
            raise HTTPError(400, _safe_message(error)) from error
        return clip, document, text, words

    def _clip_scenario(self, page: Any, clip: str) -> str:
        """The scenario name the clip's newest evaluation used."""
        newest = max(page.clips[clip], key=lambda i: str(i.record.get("finished_at")))
        return str(newest.results.get("scenario") or "scenario")

    def _check(self, page: Any, clip: str, text: str, words: str) -> dict[str, Any]:
        from evalkit.cli_util import to_jsonable
        from evalkit.scenario_check import check_clip

        _, npz, _ = self._clip_npz(page, clip)[0]
        with tempfile.TemporaryDirectory() as folder:
            scenario = Path(folder) / "scenario.yaml"
            scenario.write_text(text, encoding="utf-8")
            r = check_clip(clip, npz, None, scenario=str(scenario))
        return self.public(
            untyped(to_jsonable)(
                {
                    "clip": clip,
                    "sentence": words,
                    "windows": r.get("windows", []),
                    "trigger": r["trigger"],
                    "success": r["success"],
                    "flags": r["flags"],
                    "n_frames": r["n_frames"],
                    "fps": r["fps"],
                    "scope": "human reference only; the robot is not involved",
                }
            )
        )

    def validate(self, name: str, payload: Any) -> dict[str, Any]:
        """Check a scenario (builder `choices` or a Rules `scenario`) on the clip's human
        reference: its windows, trigger and success, without the robots."""
        page = self.page(name)
        clip, _document, text, words = self._scenario_request(page, payload)
        return self._check(page, clip, text, words)

    def _physics_model(self, item: Any) -> Path:
        """The model the run was simulated with, resolved and verified as `evaluate` resolves it
        (the server's evaluation config of the same name, else the run's recorded setup), so its
        physics section can be computed again. A run whose model cannot be found, or whose Outcome
        or model changed after its evaluation, cannot be applied: HTTPError 409 says why."""
        import dataclasses

        from .config import CONFIG_SCHEMA, FINALIZED_STATUSES, parse_evaluation_config
        from .context import resolve_context
        from .errors import EvaluationError
        from .webui import _run_labels

        label = _run_labels([item])[item.key]
        config = self.configs.get(str(item.record.get("name")))
        if config is None:
            config = parse_evaluation_config(
                {
                    "schema": CONFIG_SCHEMA,
                    "name": str(item.record.get("name")),
                    "robot": "g1_mjlab",
                    "clip": item.clip,
                    "method": item.method,
                    "statuses": list(FINALIZED_STATUSES),
                },
                item.entry.directory,
            )
        else:
            config = dataclasses.replace(
                config, clip=item.clip, method=item.method, statuses=FINALIZED_STATUSES
            )
        try:
            context = resolve_context(item.entry.directory, config)
        except (EvaluationError, OSError) as error:
            raise HTTPError(
                409, f"run {label}: its physics cannot be computed again: {_safe_message(error)}"
            ) from error
        recorded = item.record.get("outcome") or {}
        for key in ("database_sha256", "reference_sha256", "model_bundle_sha256"):
            if context.model is not None and recorded.get(key) != getattr(context, key):
                raise HTTPError(
                    409,
                    f"run {label}: its outcome or model changed after the evaluation ({key}); "
                    "evaluate it again before applying a scenario",
                )
        if context.model is None:
            raise HTTPError(
                409,
                f"run {label}: its physics cannot be computed again with your scenario: "
                f"{context.unsupported or 'its model was not found'}. Start the results server "
                "with --evaluation-config naming the run's models or setup, or evaluate it again",
            )
        return context.model

    def _apply_units(self, page: Any, clip: str) -> list[dict[str, Any]]:
        """One unit of work per evaluation of the clip that Apply computes again: the newest
        evaluation of each column (its report is the column on the page) and every physics run
        (each keeps its run ID as its mode)."""
        from .webui import _columns, _run_labels

        columns = _columns(page.items)
        labels = _run_labels(page.items)
        newest: dict[str, Any] = {}
        units = []
        for item in sorted(
            page.clips[clip], key=lambda i: str(i.record.get("finished_at")), reverse=True
        ):
            column = columns[item.key]
            npz = artifacts.contained_file(item.folder, f"common/{item.clip}_{item.method}.npz")
            robot = artifacts.contained_file(item.folder, "inputs/robot.yaml")
            if npz is None or robot is None:
                continue
            representative = column not in newest
            newest.setdefault(column, item)
            physics = (item.results.get("physics") or {}).get("status") == "available"
            if not (representative or physics):
                continue
            results = item.results
            units.append(
                {
                    "evaluation": item.key,
                    "evaluation_id": item.record.get("evaluation_id"),
                    "column": column,
                    "mode": item.mode,
                    "run": labels[item.key],
                    "npz": str(npz),
                    "robot": str(robot),
                    "options": results.get("options") or {},
                    "thresholds": results.get("thresholds"),
                    "profiles": results.get("profiles") or [],
                    "metrics": results.get("metrics") or [],
                    "representative": representative,
                    "outcome": str(item.entry.directory) if physics else None,
                    "model": str(self._physics_model(item)) if physics else None,
                }
            )
        if not newest:
            raise HTTPError(409, f"clip {clip} has no converted clip in its evaluations")
        return units

    def apply(self, name: str, payload: Any, timeout: float = APPLY_TIMEOUT_S) -> dict[str, Any]:
        """Check the scenario on the human clip like /api/validate, then compute every
        evaluation of the clip again with it (`applying`), into a new folder of the state folder:
        the kinematic report of each column, the physics section of each physics run (read again
        from its Outcome) and the per-frame curves. Returns the page data, the physics blocks by
        column and run, the report records, the scenario and the check."""
        from evalkit.cli_util import to_jsonable
        from evalkit.page_data import page_data_from_records

        from .errors import EvaluationUnavailable, require_evaluator

        try:  # showing saved evaluations needs the core only; computing them again, the simulator
            require_evaluator()
        except EvaluationUnavailable as error:
            raise HTTPError(409, "Apply computes evaluations again: " + str(error)) from error
        page = self.page(name)
        clip, document, text, words = self._scenario_request(page, payload)
        check = self._check(page, clip, text, words)
        units = self._apply_units(page, clip)
        threshold_doc = payload.get("thresholds")
        if threshold_doc is not None:
            from .applying import unit_thresholds

            try:
                for unit in units:
                    unit["thresholds"] = (
                        unit_thresholds(unit).with_document(threshold_doc).snapshot()
                    )
            except (ValueError, TypeError, AttributeError) as error:
                raise HTTPError(400, f"invalid thresholds: {_safe_message(error)}") from error
        if not self._apply_lock.acquire(blocking=False):
            raise HTTPError(429, "another apply is still running")
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{uuid.uuid4().hex[:6]}"
        out = self.state / "applied" / name / stamp
        started = time.time()
        try:
            out.mkdir(parents=True)
            (out / "scenario.yaml").write_text(text, encoding="utf-8")
            job = {
                "out": str(out),
                "scenario": str(out / "scenario.yaml"),
                "scenario_name": str(document.get("name")),
                "units": units,
            }
            (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
            command = [sys.executable, "-m", "interactionbench.evaluation.applying", "job.json"]
            try:
                done = subprocess.run(
                    command, capture_output=True, text=True, timeout=timeout, cwd=out
                )
            except subprocess.TimeoutExpired:
                raise HTTPError(
                    504, f"the report took longer than {timeout:g} s and was stopped"
                ) from None
            if done.returncode != 0 or not (out / "report.json").is_file():
                self.log.error("apply %s/%s failed:\n%s\n%s", name, stamp, done.stdout, done.stderr)
                tail = " ".join((done.stderr or done.stdout or "").strip().splitlines()[-2:])
                raise HTTPError(
                    400, "the report failed: " + redact_text(tail, self.redact_roots)[:300]
                )
            records = json.loads((out / "report.json").read_text(encoding="utf-8"))
            physics = json.loads((out / "physics.json").read_text(encoding="utf-8"))
            curves = json.loads((out / "curves.json").read_text(encoding="utf-8"))
            check_applied(records, physics, curves)
            computed = json.loads((out / "units.json").read_text(encoding="utf-8"))
            data = page_data_from_records(records)
            evaluations = _applied_evaluations(computed, clip)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
        finally:
            self._apply_lock.release()
        for table in data["tables"]:
            if table["clip_id"] == clip and curves.get("status") == "available":
                table["curves"] = curves["curves"]
        shown: dict[str, dict[str, Any]] = {}
        for column, per_mode in physics.items():
            for mode, block in per_mode.items():
                block = json.loads(json.dumps(block))
                (block.get("interaction") or {}).pop("series_cm", None)
                shown.setdefault(column, {})[mode] = block
        for record in records:
            record.setdefault("clip_id", clip)
        return self.public(
            untyped(to_jsonable)(
                {
                    "clip": clip,
                    "sentence": words,
                    "scenario_yaml": text,
                    "scenario": document,
                    "folder": f"applied/{name}/{stamp}",
                    "seconds": round(time.time() - started, 1),
                    "check": {
                        k: check[k]
                        for k in ("windows", "trigger", "success", "flags", "n_frames", "fps")
                    },
                    "data": data,
                    "physics": shown,
                    "curves": {
                        "status": curves.get("status"),
                        "reason": curves.get("reason"),
                    },
                    "reports": records,
                    # every unit computed again, by its evaluation's identity (Full results)
                    "evaluations": evaluations,
                    "runs": [
                        {
                            "column": u["column"],
                            "mode": u["mode"],
                            "run": u["run"],
                            "physics": u["outcome"] is not None,
                        }
                        for u in units
                    ],  # fmt: skip
                }
            )
        )

    def types(self, payload: Any | None = None, *, set_name: str | None = None) -> dict[str, Any]:
        from evalkit.library import add_user_type, library_data

        from .webui import library_for_items

        page = self.page(set_name) if set_name is not None else None
        with self._types_lock:
            result = {}
            if payload is not None:
                body = _object(payload, {"name", "based_on"}, set())
                evaluated_types = (
                    library_for_items(page.items, library_data(user_dir=self.user_dir))["types"]
                    if page is not None
                    else []
                )
                added = add_user_type(
                    body.get("name"),
                    body.get("based_on"),
                    self.user_dir,
                    evaluated_types=evaluated_types,
                )
                result["added"] = added["id"]
            library = library_data(user_dir=self.user_dir)
            if page is not None:
                library = library_for_items(page.items, library)
            result["types"] = library["types"]
        return self.public(result)

    # -- the static results site of a set (evalkit export-site) --
    def site(self, page: Any, rest: str) -> Response:
        """A file of the set's static site (built once per page fingerprint into the state
        folder), including its nested files (charts, videos). The site's scenario builder is
        served with its requests pointed at this set's endpoints (`/sets/NAME/api/...`), as the
        set's own builder is; the files on disk stay exactly what `evalkit export-site` wrote."""
        from .static_site import build_site, site_files, source_identity

        name = rest or "index.html"
        if not artifacts.safe_relative(name) or len(name.split("/")) > 6:
            raise HTTPError(404, "not part of the site")
        folder = (
            self.state / "sites" / f"{page.name}-{page.fingerprint[:16]}-{source_identity()[:16]}"
        )
        with self._site_lock:
            listing = self._sites.get(folder)
            if listing is None:
                if not (folder / "site-files.json").is_file():
                    if folder.exists() or folder.is_symlink():
                        # A partial site or one from an older version: made again.
                        _discard(folder)
                    build_site(page, folder, self.log, self.redact_roots)
                try:
                    listing = site_files(folder)
                except (OSError, ValueError) as error:
                    raise HTTPError(409, "the site's file list is unreadable") from error
                self._sites[folder] = listing
        if name not in listing:
            raise HTTPError(404, "not part of the site")
        path = artifacts.contained_file(folder, name)
        if path is None:
            raise HTTPError(404, "not part of the site")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != listing[name]:
            raise HTTPError(409, "the site file changed after it was built")
        if name == "builder.html":
            # The site's builder sits one folder below the set's endpoints.
            data = _builder_html(data.decode("utf-8"), page, "../api/").encode()
        if name in ("index.html", "overview.html", "builder.html"):
            data = _evaluation_navigation(data.decode("utf-8"), page.name).encode()
        kind = TYPES.get(path.suffix.lower(), "application/octet-stream")
        return Response(200, data, kind)

    # -- dispatch --
    def handle(self, method: str, target: str, body: Any | None) -> Response:
        path = urlsplit(target).path
        if "\\" in path or "\0" in path or _CONTROL.search(path):
            raise HTTPError(400, "bad path")
        parts = _segments(path)
        # Checked after percent-decoding: no component may hold a separator, a control character
        # (CR/LF would split a response header) or be a dot segment.
        if any(
            p in (".", "..") or "/" in p or "\\" in p or _CONTROL.search(p) is not None
            for p in parts
        ):
            raise HTTPError(400, "bad path")
        if method == "POST":
            return self._post(parts, body)
        if parts == [""] or parts == ["index.html"]:
            return _resource_response("results.html")
        if len(parts) == 1 and parts[0] in ("help.js", "help.css"):
            from .webui import page_asset

            name = "js/15_help.js" if parts[0] == "help.js" else "css/help.css"
            data = page_asset(name)
            assert data is not None
            return Response(200, data, TYPES[Path(parts[0]).suffix])
        if len(parts) == 1 and parts[0] in WEB_FILES:
            return _resource_response(parts[0])
        if parts[0] == "api":
            return self._api(parts[1:])
        if parts[0] == "sets" and len(parts) >= 2:
            if not NAME.fullmatch(parts[1]):
                raise HTTPError(404, "unknown evaluation set")
            if len(parts) == 2:
                # Only a validated set name ever reaches a header value.
                return Response(301, b"", "text/plain", {"Location": f"/sets/{parts[1]}/"})
            if parts[2] == "api" and len(parts) == 4 and parts[3] == "types":
                return json_response(self.types(set_name=parts[1]))
            return self.set_file(parts[1], "/".join(parts[2:]))
        raise HTTPError(404, "not found")

    def _api(self, parts: list[str]) -> Response:
        match parts:
            case ["health"]:
                return json_response({"ok": True})
            case ["runs"]:
                return json_response(self.runs())
            case ["runs", run]:
                return json_response(self.run(run))
            case ["runs", run, "replay.json"]:
                return self.replay(run)
            case ["runs", run, "replay.assets", *asset] if asset:
                return self.replay(run, "/".join(asset))
            case ["runs", run, "evaluations", key]:
                return json_response(self.evaluation(run, key))
            case ["runs", run, "evaluations", key, "files", *name] if name:
                return self.evaluation_file(run, key, "/".join(name))
            case ["sets"]:
                return json_response(self.sets())
            case ["configs"]:
                return json_response(self.configs_list())
            case ["jobs"]:
                return json_response([job.public() for job in self.jobs.all()])
            case ["jobs", job]:
                return json_response(self.job(job))
            case ["types"]:
                return json_response(self.types())
        raise HTTPError(404, "unknown endpoint")

    def _post(self, parts: list[str], body: Any) -> Response:
        match parts:
            case ["api", "evaluate"]:
                return json_response(self.submit(body), 202)
            case ["api", "types"]:
                return json_response(self.types(body))
            case ["sets", name, "api", "types"]:
                return json_response(self.types(body, set_name=name))
            case ["sets", name, "api", "validate"]:
                return json_response(
                    _bounded(lambda: self.validate(name, body), VALIDATE_TIMEOUT_S, self.log)
                )
            case ["sets", name, "api", "apply"]:
                return json_response(self.apply(name, body))
        raise HTTPError(404, "unknown endpoint")


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _applied_evaluations(units: Any, clip: str) -> list[dict[str, Any]]:
    """Every unit Apply computed again (`applying` units.json), as the page's evaluation entries
    (`webui.evaluation_entries`): its evaluation key, column, mode and run, and its own records
    with its own table (its passing targets). The column's newest evaluation names the applied
    report's records (`records_in`), which are its own; no unit is given another's records. Each
    unit's records and curves are checked like the report's (`evalkit.schemas`)."""
    from evalkit.schemas import check, check_records

    from .webui import own_table

    if not isinstance(units, list):
        raise ValueError("units.json is not a list of units")
    entries = []
    for unit in units:
        records = list(check_records(unit["records"], "units.json: report records"))
        if unit.get("curves") is not None:
            check(unit["curves"], "gap_curves", "units.json: gap_curves")
        for record in records:
            record.setdefault("clip_id", clip)
        entry: dict[str, Any] = {
            "id": unit["evaluation"],
            "evaluation_id": unit.get("evaluation_id"),
            "clip": clip,
            "column": unit["column"],
            "mode": unit["mode"],
            "run": unit["run"],
            "representative": bool(unit["representative"]),
            "physics": bool(unit["physics"]),
            "thresholds": unit.get("thresholds"),
            "settings": unit.get("settings"),
        }
        if entry["representative"]:
            entry["records_in"] = "reports"
        else:
            entry["records"] = records
            entry["table"] = own_table(records, clip, unit.get("curves"))
        entries.append(entry)
    return entries


def _discard(path: Path) -> None:
    """Move a derived folder of the state folder aside and delete it."""
    if path.is_symlink() or not path.is_dir():
        path.unlink()
        return
    aside = path.with_name(f".{path.name}-discarded-{uuid.uuid4().hex[:8]}")
    os.replace(path, aside)
    shutil.rmtree(aside, ignore_errors=True)


def _evaluation_navigation(html: str, name: str) -> str:
    """Deterministic context links for directly opened secondary pages of a saved set."""
    base = "/sets/" + quote(name, safe="") + "/"
    links = (
        ("/", "All runs"),
        (base + "#viewer", "Viewer"),
        (base + "#rules", "Rules"),
        (base + "#results", "Results"),
        (base + "site/overview.html", "Overview"),
        (base + "builder.html", "Scenario builder"),
    )
    nav = (
        '<nav class="evaluation-nav" aria-label="Evaluation navigation">'
        + "".join(
            '<a href="' + escape(url, quote=True) + '">' + label + "</a>" for url, label in links
        )
        + "</nav>"
    )
    style = (
        "<style>.evaluation-nav{display:flex;flex-wrap:wrap;gap:8px 18px;flex-basis:100%;"
        "padding:8px 0;font:13px system-ui}.evaluation-nav a:focus-visible{"
        "outline:3px solid currentColor;outline-offset:3px}</style>"
    )
    return html.replace("</head>", style + "</head>", 1).replace("</header>", nav + "</header>", 1)


def _builder_html(html: str, page: Any, endpoint: str) -> str:
    """The evaluator's scenario builder page with its `/api/...` requests sent to `endpoint`
    (relative to the page) and the set's first clip as the clip to check."""
    shim = (
        "<script>"
        "(() => { const f = window.fetch.bind(window); window.fetch = (u, o) => "
        f'f(typeof u === "string" && u.startsWith("/api/") ? {json.dumps(endpoint)} + u.slice(5)'
        " : u, o); })();"
        "</script>"
    )
    clip = escape(str(next(iter(page.clips), "")), quote=True)
    html = html.replace("<head>", "<head>\n" + shim, 1)
    return html.replace(
        'id="vclip" type="text" value="377"', f'id="vclip" type="text" value="{clip}"'
    )


def _segments(path: str) -> list[str]:
    """The percent-decoded components of a URL path after its leading slash ("" for the root).
    A component that does not decode to UTF-8 text is a bad request."""
    if not path.startswith("/"):
        raise HTTPError(400, "bad path")
    try:
        return [unquote(part, errors="strict") for part in path.split("/")[1:]]
    except UnicodeDecodeError:
        raise HTTPError(400, "bad path") from None


def _bounded(work: Callable[[], Any], timeout: float, log: logging.Logger | None = None) -> Any:
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["ok"] = work()
        except BaseException as error:  # noqa: BLE001 - re-raised in the request thread
            box["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        if log is not None:
            # Diagnose a blocked/slow operation in the local server log. Stack
            # source locations only: never serialize request values or locals,
            # and never send this diagnostic to the browser.
            frame = sys._current_frames().get(thread.ident) if thread.ident is not None else None
            log.error(
                "Scenario validation exceeded its %.1f s budget; worker stack:\n%s",
                timeout,
                "".join(traceback.format_stack(frame)) if frame is not None else "unavailable",
            )
        raise HTTPError(504, f"took longer than {timeout:g} s")
    if "error" in box:
        raise box["error"]
    return box["ok"]


def _object(payload: Any, required: set[str], optional: set[str]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise HTTPError(400, "the body must be a JSON object")
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - required - optional)
    if missing or unknown:
        raise HTTPError(400, f"missing fields {missing}, unknown fields {unknown}")
    return payload


def _replay_status(summary: dict[str, Any]) -> dict[str, Any]:
    classification = summary.get("classification")
    if classification not in ("completed", "terminated", "failed", "cancelled"):
        return {"status": "unavailable", "reason": f"the outcome is {classification}"}
    if summary.get("last_verified_tick") is None:
        return {"status": "unavailable", "reason": "the outcome has no state sample"}
    return {"status": "available", "reason": None}


def _resource_response(name: str) -> Response:
    folder = Path(__file__).resolve().parent / "web"
    data = (folder / name).read_bytes()
    return Response(200, data, TYPES[Path(name).suffix], {"Cache-Control": "no-store"})


def _file_response(name: str, data: bytes, download: bool = False) -> Response:
    suffix = Path(name).suffix.lower()
    kind = TYPES.get(suffix) or mimetypes.guess_type(name)[0] or "application/octet-stream"
    headers = {"Cache-Control": "no-store"}
    if download and suffix not in (".png", ".jpg", ".svg", ".json", ".txt", ".csv"):
        headers["Content-Disposition"] = f'attachment; filename="{Path(name).name}"'
    return Response(200, data, kind, headers)


# ---- HTTP ------------------------------------------------------------------------------------


def make_handler(app: ResultsApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "interactionbench-results"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
            app.log.info("%s %s", self.address_string(), format % args)

        def _allowed_hosts(self) -> set[str]:
            port = cast(tuple[str, int], self.server.server_address)[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

        def _send(self, response: Response, head: bool = False) -> None:
            if any(_CONTROL.search(f"{k}{v}") for k, v in response.headers.items()):
                # Never write a header that a control character would split (defence in depth:
                # every route builds its headers from validated values).
                app.log.error("refused a response header with a control character: %r", self.path)
                response = json_response({"error": "internal error"}, 500)
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if not head:
                try:
                    self.wfile.write(response.body)
                except (BrokenPipeError, ConnectionResetError):
                    app.log.info("%s closed the connection before the response ended", self.path)

        def _error(self, status: int, message: str, diagnostic: str | None = None) -> None:
            body: dict[str, Any] = {"error": message}
            if diagnostic is not None:
                body["diagnostic"] = diagnostic
            self._send(json_response(body, status))

        def _serve(self, method: str) -> None:
            if (self.headers.get("Host") or "") not in self._allowed_hosts():
                return self._error(403, "the Host header must name this local server")
            tag = self.headers.get("If-None-Match")
            body: Any = None
            if method == "POST":
                expected = {f"http://{host}" for host in self._allowed_hosts()}
                if self.headers.get("Origin") not in expected:
                    return self._error(
                        403, "requests that change anything must come from this page"
                    )
                if (self.headers.get("Content-Type") or "").split(";")[
                    0
                ].strip() != "application/json":
                    return self._error(415, "the body must be application/json")
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length <= 0 or length > MAX_BODY:
                    return self._error(413, f"the body must be 1..{MAX_BODY} bytes")
                try:
                    body = json.loads(self.rfile.read(length))
                except ValueError:
                    return self._error(400, "the body is not JSON")
            try:
                response = app.handle(method if method == "POST" else "GET", self.path, body)
            except HTTPError as error:
                return self._error(error.status, redact_text(error.message, app.redact_roots))
            except (InteractionBenchError, ValueError, OSError) as error:
                diagnostic = uuid.uuid4().hex[:12]
                app.log.error(
                    "%s %s diagnostic %s\n%s",
                    method,
                    self.path,
                    diagnostic,
                    "".join(traceback.format_exception(error)),
                )
                return self._error(400, _safe_message(error), diagnostic)
            except Exception as error:  # noqa: BLE001 - never crash the server or leak a trace
                diagnostic = uuid.uuid4().hex[:12]
                app.log.error(
                    "%s %s diagnostic %s\n%s",
                    method,
                    self.path,
                    diagnostic,
                    "".join(traceback.format_exception(error)),
                )
                return self._error(500, f"internal error ({type(error).__name__})", diagnostic)
            if tag is not None and response.status == 200 and response.headers.get("ETag") == tag:
                response = Response(304, b"", response.content_type, response.headers)
            self._send(response, head=method == "HEAD" or response.status == 304)

        def do_GET(self) -> None:  # noqa: N802 - stdlib name
            self._serve("GET")

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib name
            self._serve("HEAD")

        def do_POST(self) -> None:  # noqa: N802 - stdlib name
            self._serve("POST")

    return Handler


def make_server(app: ResultsApp, port: int = 8780) -> ThreadingHTTPServer:
    """An HTTP server on 127.0.0.1:`port` (0 picks a free port) answering with `app`."""
    server = _Server((HOST, port), make_handler(app))
    server.daemon_threads = True
    server.app = app
    return server


class _Server(ThreadingHTTPServer):
    """Errors outside a request handler (a client that vanished) go to the server log."""

    app: ResultsApp

    def handle_error(self, request: Any, client_address: Any) -> None:
        self.app.log.error("connection error from %s\n%s", client_address, traceback.format_exc())


def serve_results(
    runs: Iterable[Path],
    *,
    port: int = 8780,
    open_browser: bool = False,
    evaluation_configs: Iterable[Path] = (),
    state: Path | None = None,
    web_viewer: Path | None = None,
    max_depth: int | None = None,
    echo: Callable[[str], None] | None = None,
) -> int:
    """Run the results server until Ctrl-C. Returns the exit status. The startup lines (the first
    names the URL) are flushed at once, so a program reading the output can find the port."""
    if echo is None:

        def echo(line: str) -> None:
            print(line, flush=True)

    app = ResultsApp(
        runs,
        state=state,
        evaluation_configs=evaluation_configs,
        web_viewer=web_viewer,
        max_depth=max_depth,
    )
    try:
        server = make_server(app, port)
    except OSError as error:
        app.close()
        raise InteractionBenchError(f"Cannot listen on {HOST}:{port}: {error}") from error
    url = f"http://{HOST}:{server.server_address[1]}/"
    echo(f"results for {len(app.catalog.roots)} run folder(s) at {url} (local only; Ctrl-C stops)")
    echo(f"  state folder: {app.state}")
    echo(f"  3D viewer: {app.viewer_note}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        echo("stopped")
    finally:
        server.server_close()
        app.close()
    return 0
