"""The retained evaluator server must honor HTTP and contain the site it serves."""

import json
import socket
import threading

import pytest

from evalkit.serve import make_server


@pytest.fixture
def legacy(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("public index")
    server = make_server(site, 0, user_dir=tmp_path / "user-types")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, site, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def exchange(server, method, path, *, headers=(), body=b""):
    host = f"127.0.0.1:{server.server_address[1]}"
    request = f"{method} {path} HTTP/1.0\r\nHost: {host}\r\n"
    request += "".join(f"{key}: {value}\r\n" for key, value in headers)
    with socket.create_connection(server.server_address, timeout=10) as connection:
        connection.sendall(request.encode("ascii") + b"\r\n" + body)
        chunks = []
        while chunk := connection.recv(65536):
            chunks.append(chunk)
    response = b"".join(chunks)
    assert b"\r\n\r\n" in response, response
    head, payload = response.split(b"\r\n\r\n", 1)
    return int(head.split()[1]), head, payload


@pytest.mark.parametrize("path", ["/index.html", "/api/types"])
def test_head_returns_headers_without_a_response_body(legacy, path):
    code, headers, body = exchange(legacy[0], "HEAD", path)
    assert code == 200 and b"Content-Length:" in headers
    assert body == b""


def test_cross_origin_type_creation_is_rejected_without_writing(legacy):
    payload = json.dumps({"name": "Foreign page", "based_on": "handshake"}).encode()
    code, _, _ = exchange(
        legacy[0],
        "POST",
        "/api/types",
        headers=[
            ("Origin", "https://foreign.invalid"),
            ("Content-Type", "text/plain"),
            ("Content-Length", str(len(payload))),
        ],
        body=payload,
    )
    assert code == 403
    assert not (legacy[2] / "user-types").exists()


@pytest.mark.parametrize("lengths", [["not-an-integer"], ["2", "2"]])
def test_invalid_content_length_gets_an_http_error_not_a_disconnect(legacy, lengths):
    code, _, body = exchange(
        legacy[0],
        "POST",
        "/api/validate",
        headers=[("Content-Type", "application/json"), *[("Content-Length", n) for n in lengths]],
        body=b"{}",
    )
    assert code == 400
    assert "Content-Length" in json.loads(body)["error"]


def test_mutating_requests_require_json_content_type(legacy):
    code, _, _ = exchange(
        legacy[0],
        "POST",
        "/api/types",
        headers=[("Content-Type", "text/plain"), ("Content-Length", "2")],
        body=b"{}",
    )
    assert code == 415


def test_same_origin_json_type_creation_still_works(legacy):
    payload = json.dumps({"name": "Browser type", "based_on": "handshake"}).encode()
    code, _, body = exchange(
        legacy[0],
        "POST",
        "/api/types",
        headers=[
            ("Origin", f"http://127.0.0.1:{legacy[0].server_address[1]}"),
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(payload))),
        ],
        body=payload,
    )
    assert code == 200 and json.loads(body)["added"] == "browser_type"
    assert (legacy[2] / "user-types").is_dir()


def test_a_link_to_a_public_asset_inside_the_site_still_works(legacy):
    (legacy[1] / "asset.txt").write_text("public asset")
    (legacy[1] / "asset-link.txt").symlink_to("asset.txt")
    code, _, body = exchange(legacy[0], "GET", "/asset-link.txt")
    assert code == 200 and body == b"public asset"


@pytest.mark.parametrize("kind", ["file", "directory", "index"])
def test_static_routes_never_follow_a_link_outside_the_site(legacy, kind):
    private = legacy[2] / "private"
    private.mkdir()
    secret = private / "hidden.txt"
    secret.write_text("PRIVATE_SYNTHETIC_PROBE")
    if kind == "file":
        (legacy[1] / "outside.txt").symlink_to(secret)
        path = "/outside.txt"
    elif kind == "directory":
        (legacy[1] / "outside").symlink_to(private, target_is_directory=True)
        path = "/outside/hidden.txt"
    else:
        (legacy[1] / "index.html").unlink()
        (legacy[1] / "index.html").symlink_to(secret)
        path = "/"
    code, _, body = exchange(legacy[0], "GET", path)
    assert code == 404
    assert b"PRIVATE_SYNTHETIC_PROBE" not in body


@pytest.mark.parametrize("endpoint", ["apply", "types", "validate"])
def test_api_errors_do_not_expose_private_paths_or_provider_output(legacy, monkeypatch, endpoint):
    import evalkit.serve as serving

    marker = "PRIVATE_DIAGNOSTIC_PROBE /outside/private/provider.txt"

    def failed(*args, **kwargs):
        if endpoint == "apply":
            raise serving.ApplyError("the report failed: " + marker)
        if endpoint == "validate":
            raise ValueError("no converted clip: " + marker)
        raise OSError(marker)

    monkeypatch.setattr(
        serving,
        {"apply": "apply_request", "types": "add_user_type", "validate": "validate_request"}[
            endpoint
        ],
        failed,
    )
    payload = json.dumps({"clip": "377", "name": "Test type", "based_on": "handshake"}).encode()
    code, _, body = exchange(
        legacy[0],
        "POST",
        "/api/" + endpoint,
        headers=[("Content-Type", "application/json"), ("Content-Length", str(len(payload)))],
        body=payload,
    )
    assert code == 400
    result = json.loads(body)
    assert result["diagnostic"]
    assert b"PRIVATE_DIAGNOSTIC_PROBE" not in body and b"/outside/private" not in body
    assert exchange(legacy[0], "GET", "/index.html")[0] == 200
