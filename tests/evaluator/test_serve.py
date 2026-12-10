import json
import threading
import urllib.error
import urllib.request

import pytest

from evalkit.io import save_npz
from evalkit.serve import HOST, MAX_BODY, make_server, validate_request
from evalkit.synthetic import make_clip

CH = {
    "name": "t",
    "interaction": "handshake",
    "trigger_cm": 35,
    "trigger_min_frames": 5,
    "success": {"cm": 30, "min_frames": 10},
}


@pytest.fixture()
def env(tmp_path):
    save_npz(
        make_clip(clip_id="377", method="omni", T=120, contact_frames=(40, 80)),
        tmp_path / "377_omni.npz",
    )
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("hi")
    srv = make_server(site, 0, str(tmp_path))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, tmp_path
    srv.shutdown()
    srv.server_close()


def post(srv, body, path="/api/validate", host=None):
    req = urllib.request.Request(
        f"http://{HOST}:{srv.server_address[1]}{path}",
        data=body if isinstance(body, bytes) else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Host": host} if host else {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_binds_to_loopback_only(env):
    assert env[0].server_address[0] == "127.0.0.1"


def test_validate_runs_the_human_check(env):
    code, j = post(env[0], {"choices": CH, "clip": "377"})
    assert code == 200 and j["windows"][0]["start"] == 40 and j["success"]["success"] is True
    assert "human reference only" in j["scope"] and "within 30 cm" in j["sentence"]


def test_validate_rejects_bad_requests(env):
    srv = env[0]
    assert post(srv, {"choices": {**CH, "trigger_cm": -1}, "clip": "377"})[0] == 400
    assert post(srv, {"choices": CH, "clip": "../../etc"})[0] == 400
    assert (
        post(srv, {"choices": CH, "clip": "1137"})[0] == 400
    )  # listed in clips.yaml but no converted npz here
    assert post(srv, b"not json")[0] == 400
    assert post(srv, b"x" * (MAX_BODY + 1))[0] == 413
    assert post(srv, {"choices": CH}, path="/api/other")[0] == 404
    assert post(srv, {"choices": CH, "clip": "377"}, host="evil.example")[0] == 403


def test_static_files_are_served(env):
    with urllib.request.urlopen(
        f"http://{HOST}:{env[0].server_address[1]}/index.html", timeout=10
    ) as r:
        assert r.read() == b"hi"


def test_validate_request_is_pure_and_writes_nothing(tmp_path):
    save_npz(
        make_clip(clip_id="377", method="omni", T=120, contact_frames=(40, 80)),
        tmp_path / "377_omni.npz",
    )
    before = sorted(p.name for p in tmp_path.iterdir())
    validate_request({"choices": CH, "clip": "377"}, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == before
