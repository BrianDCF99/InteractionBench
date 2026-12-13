"""`python -m evalkit serve`: a LOCAL static server for an exported site plus bounded endpoints:
POST /api/validate, POST /api/apply, GET and POST /api/types.

Binds to 127.0.0.1 only (the host option is not offered). /api/validate takes {"choices": {...},
"clip": "377"}, builds the
scenario with the same code as `evalkit new-scenario`, and runs the check-scenarios detector on the
HUMAN reference of one
clip. It writes nothing. Bounds: request body <= 10 kB, clip must be listed in configs/clips.yaml
and have a converted npz,
the computation gets 20 s, Host must be 127.0.0.1/localhost (blocks DNS-rebinding pages).

/api/apply takes the same body, validates it like /api/validate, then runs `evalkit report` (a
child process, killed after 120 s) on
the converted clips of that clip id with the scenario written to a NEW folder
site/applied/<timestamp>/ (never results/ or data/).
It returns the check, the scenario text and the page data of the new report.json. The folder is
deleted if the report fails.

GET /api/types lists the interaction types; POST /api/types {"name", "based_on"} adds one of yours
(evalkit.library.add_user_type): a scenario
copy and one entry under configs/user/ only, never the shipped files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cli_util import to_jsonable
from .library import USER_DIR, add_user_type, library_data
from .page_data import page_data
from .resources import site_root
from .scenario_check import check_clip
from .scenarios.builder import scenario_yaml, sentence
from .scenarios.scenario import load_clip_defaults

HOST = "127.0.0.1"
MAX_BODY = 10_000
TIMEOUT_S = 20.0
APPLY_TIMEOUT_S = 120.0
# None: resolved when used, as resources.site_root() / "applied" (EVALKIT_SITE_ROOT or ./site),
# never inside the package.
APPLIED_ROOT = None
APPLY_VARIANTS = ("gmr", "omni")
_apply_lock = threading.Lock()
_types_lock = threading.Lock()


class ApplyError(RuntimeError):
    pass


def rules_page_yaml(text: str) -> str:
    """The scenario text the Rules page asked for, marked as written by it (the loader then
    records every threshold's origin as the Rules page)."""
    return text + ("" if text.endswith("\n") else "\n") + "provenance: {created_by: rules_page}\n"


def validate_request(
    payload: dict, npz_dir="data/common", clips_config=None, method="omni"
) -> dict:
    """Pure part of the endpoint (also what the tests call). Raises ValueError for a bad request."""
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    clip = str(payload.get("clip", ""))
    if clip not in load_clip_defaults(clips_config):
        raise ValueError(f"clip {clip!r} is not listed in the clips config")
    npz = Path(npz_dir) / f"{clip}_{method}.npz"
    if not npz.is_file():
        raise ValueError(f"no converted clip for {clip} ({npz})")
    text = rules_page_yaml(scenario_yaml(payload.get("choices")))  # ValueError on bad choices
    with (
        tempfile.TemporaryDirectory() as d
    ):  # check_clip loads a YAML path; the file is removed right after
        p = Path(d) / "scenario.yaml"
        p.write_text(text)
        r = check_clip(clip, npz, clips_config, scenario=str(p))
    return to_jsonable(
        {
            "clip": clip,
            "sentence": sentence(payload["choices"]),
            "windows": r.get("windows", []),
            "trigger": r["trigger"],
            "success": r["success"],
            "flags": r["flags"],
            "n_frames": r["n_frames"],
            "fps": r["fps"],
            "scope": "human reference only; the robot is not involved",
        }
    )


def _report_command(files, scenario, out, ratio_from, extra=()):
    cmd = [
        sys.executable,
        "-m",
        "evalkit",
        "report",
        "--clips",
        *map(str, files),
        "--scenario",
        str(scenario),
        "--out",
        str(out),
        "--no-plots",
        "--no-color",
        "--profiles",
        "anatomical",
    ]
    return cmd + (["--ratio-from", ratio_from] if ratio_from else []) + list(extra)


def _check_applied_root(root) -> Path:
    root = Path(root) if root is not None else site_root() / "applied"
    if root.name != "applied" or root.parent.name != "site":
        raise ValueError(f"the report folder must be under site/applied/, not {root}")
    return root


def apply_request(
    payload: dict,
    npz_dir="data/common",
    clips_config=None,
    applied_root=APPLIED_ROOT,
    timeout=APPLY_TIMEOUT_S,
    report_args=(),
) -> dict:
    """Validate like /api/validate, then run the report into a NEW folder under site/applied/.
    Deletes that folder if anything fails."""
    root = _check_applied_root(applied_root)
    check = validate_request(
        payload, npz_dir, clips_config
    )  # clip, choices and the converted clip are checked here
    clip = str(payload["clip"])
    files = [
        Path(npz_dir) / f"{clip}_{v}.npz"
        for v in APPLY_VARIANTS
        if (Path(npz_dir) / f"{clip}_{v}.npz").is_file()
    ]
    if not files:
        raise ValueError(f"no converted {'/'.join(APPLY_VARIANTS)} clip for {clip} in {npz_dir}")
    text = rules_page_yaml(scenario_yaml(payload["choices"]))
    out = root / (time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1e6) % 1_000_000:06d}")
    if out.exists():
        raise ValueError(f"refusing to overwrite {out}")
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    t0 = time.time()
    try:
        (out / "scenario.yaml").write_text(text)
        cmd = _report_command(
            files,
            out / "scenario.yaml",
            out,
            "gmr" if any(f.stem.endswith("_gmr") for f in files) else None,
            report_args,
        )
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ApplyError(f"the report took longer than {timeout:g} s and was stopped") from None
        if cp.returncode != 0 or not (out / "report.json").is_file():
            tail = " ".join((cp.stderr or cp.stdout or "").strip().splitlines()[-3:])[:400]
            raise ApplyError(f"the report failed (exit {cp.returncode}): {tail}")
        data = page_data([out / "report.json"])
    except BaseException:
        if root.resolve() in out.resolve().parents:  # only ever delete the folder this call created
            shutil.rmtree(out, ignore_errors=True)
        raise
    return to_jsonable(
        {
            "clip": clip,
            "sentence": check["sentence"],
            "scenario_yaml": text,
            "folder": f"site/applied/{out.name}",
            "seconds": round(time.time() - t0, 1),
            "check": {
                k: check[k] for k in ("windows", "trigger", "success", "flags", "n_frames", "fps")
            },
            "data": data,
        }
    )


class Handler(SimpleHTTPRequestHandler):
    npz_dir, clips_config, applied_root, apply_timeout, report_args = (
        "data/common",
        None,
        APPLIED_ROOT,
        APPLY_TIMEOUT_S,
        (),
    )
    user_dir = USER_DIR

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def _error(self, error):
        diagnostic = uuid.uuid4().hex[:12]
        # Details stay in the operator's stderr, never in the served site or API.
        self.log_error("request failed (%s): %s: %s", diagnostic, type(error).__name__, error)
        if isinstance(error, ApplyError):
            message = "the report failed"
        elif isinstance(error, ValueError):
            message = str(error)
            if (
                not message
                or len(message) > 500
                or any(char in message for char in ("/", "\\", "\n", "\r"))
                or "Traceback" in message
            ):
                message = "Invalid request; see the server diagnostic"
        else:
            message = "Request could not be completed; see the server diagnostic"
        return {"error": message, "diagnostic": diagnostic}

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "Host must be 127.0.0.1 or localhost"})
        if self.path == "/api/types":
            return self._types(lambda: {"types": library_data(user_dir=self.user_dir)["types"]})
        super().do_GET()

    def do_HEAD(self):
        if not self._host_ok():
            return self._json(403, {"error": "Host must be 127.0.0.1 or localhost"})
        if self.path == "/api/types":
            return self._types(lambda: {"types": library_data(user_dir=self.user_dir)["types"]})
        super().do_HEAD()

    def translate_path(self, path):
        root = Path(self.directory).resolve()
        target = Path(super().translate_path(path)).resolve()
        if not target.is_relative_to(root):
            raise ValueError("outside the served site")
        return str(target)

    def send_head(self):
        try:
            target = Path(self.translate_path(self.path))
            if target.is_dir():
                root = Path(self.directory).resolve()
                # SimpleHTTPRequestHandler appends an index filename after
                # translate_path; validate that extra step as well.
                for name in ("index.html", "index.htm"):
                    index = target / name
                    if index.exists():
                        if not index.resolve().is_relative_to(root):
                            raise ValueError("outside the served site")
                        break
            return super().send_head()
        except (OSError, RuntimeError, ValueError):
            self.send_error(404, "File not found")
            return None

    def do_POST(self):
        if not self._host_ok():
            return self._json(403, {"error": "Host must be 127.0.0.1 or localhost"})
        if self.path not in ("/api/validate", "/api/apply", "/api/types"):
            return self._json(404, {"error": "unknown endpoint"})
        origins = self.headers.get_all("Origin", [])
        if origins and (len(origins) != 1 or origins[0] != f"http://{self.headers['Host']}"):
            return self._json(403, {"error": "Origin must match this server"})
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return self._json(415, {"error": "Content-Type must be application/json"})
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding") is not None:
            return self._json(400, {"error": "Content-Length must be one integer"})
        try:
            n = int(lengths[0])
        except ValueError:
            return self._json(400, {"error": "Content-Length must be one integer"})
        if n <= 0 or n > MAX_BODY:
            return self._json(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
        try:
            payload = json.loads(self.rfile.read(n))
        except ValueError:
            return self._json(400, {"error": "body is not JSON"})
        if self.path == "/api/types":
            return self._types(lambda: self._add_type(payload))
        box = {}
        apply = self.path == "/api/apply"
        if apply and not _apply_lock.acquire(blocking=False):
            return self._json(429, {"error": "another apply is still running"})

        def work():
            try:
                box["ok"] = (
                    apply_request(
                        payload,
                        self.npz_dir,
                        self.clips_config,
                        self.applied_root,
                        self.apply_timeout,
                        self.report_args,
                    )
                    if apply
                    else validate_request(payload, self.npz_dir, self.clips_config)
                )
            except (ValueError, ApplyError) as e:
                box["err"] = e
            except Exception as e:  # noqa: BLE001 (report, never crash the server)
                box["err"] = e
            finally:
                if apply:
                    _apply_lock.release()

        limit = self.apply_timeout + 15 if apply else TIMEOUT_S
        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(limit)
        if t.is_alive():
            return self._json(504, {"error": f"took longer than {limit:g} s"})
        return (
            self._json(200, box["ok"]) if "ok" in box else self._json(400, self._error(box["err"]))
        )

    def _add_type(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        with _types_lock:
            added = add_user_type(payload.get("name"), payload.get("based_on"), self.user_dir)
        return {"added": added["id"], "types": library_data(user_dir=self.user_dir)["types"]}

    def _types(self, work):
        try:
            return self._json(200, work())
        except Exception as e:  # noqa: BLE001 (masked response; details stay in local diagnostics)
            return self._json(400, self._error(e))

    def log_message(self, fmt, *args):
        pass


def make_server(
    site,
    port=8765,
    npz_dir="data/common",
    clips_config=None,
    applied_root=APPLIED_ROOT,
    apply_timeout=APPLY_TIMEOUT_S,
    report_args=(),
    user_dir=USER_DIR,
) -> ThreadingHTTPServer:
    h = type(
        "H",
        (Handler,),
        {
            "npz_dir": npz_dir,
            "clips_config": clips_config,
            "applied_root": applied_root,
            "apply_timeout": apply_timeout,
            "report_args": tuple(report_args),
            "user_dir": user_dir,
        },
    )
    return ThreadingHTTPServer((HOST, port), partial(h, directory=str(site)))


def serve(
    site,
    port=8765,
    npz_dir="data/common",
    clips_config=None,
    echo=print,
    applied_root=APPLIED_ROOT,
    user_dir=USER_DIR,
):
    srv = make_server(
        site, port, npz_dir, clips_config, applied_root=applied_root, user_dir=user_dir
    )
    echo(
        f"serving {site} at http://{HOST}:{srv.server_address[1]}/ (local only; Ctrl-C to stop)\n"
        f"  scenario builder: http://{HOST}:{srv.server_address[1]}/builder.html\n"
        "  POST /api/apply runs the report into "
        f"site/applied/<timestamp>/ (at most {APPLY_TIMEOUT_S:g} s each)"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        echo("stopped")
    finally:
        srv.server_close()
