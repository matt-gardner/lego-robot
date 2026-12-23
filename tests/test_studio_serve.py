import importlib.util
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import socket
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

SPEC = importlib.util.spec_from_file_location("studio_serve", Path(__file__).resolve().parents[1] / "deploy/studio/serve.py")
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)
INSTANCE, SESSION = "a" * 32, "262ce8a1-a359-4bcc-99fa-9fd1af852c79"


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"page")

    do_POST = do_GET

    def log_message(self, *args):
        pass


@pytest.fixture
def listener(monkeypatch):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv("DOCKYARD_SESSION_ACCESS_INSTANCE", INSTANCE)
    monkeypatch.setenv("DOCKYARD_SESSION_ACCESS_PORT", str(port))
    server = serve.session_listener(Page, "127.0.0.1", 8080)
    yield f"http://127.0.0.1:{port}/review"
    server.shutdown()
    server.server_close()


def headers(instance=INSTANCE, session=SESSION):
    return {"X-Dockyard-Grant-Instance": instance, "X-Dockyard-Grant-Session": session}


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_granted_session_uses_the_dashboard_like_a_browser(listener, method):
    with urlopen(Request(listener, headers=headers(), method=method)) as response:
        assert response.read() == b"page"


@pytest.mark.parametrize("sent, method, status", [
    ({}, "GET", 403), (headers(instance="b" * 32), "GET", 403), (headers(session="someone"), "GET", 403),
    ({"X-Dockyard-Grant-Instance": INSTANCE}, "GET", 403), ({}, "POST", 403)])
def test_other_requests_are_refused(listener, sent, method, status):
    with pytest.raises(HTTPError) as caught:
        urlopen(Request(listener, headers=sent, method=method))
    assert caught.value.code == status


def test_no_listener_unless_studio_provisions_one(monkeypatch):
    for name in ("INSTANCE", "PORT"):
        monkeypatch.delenv(f"DOCKYARD_SESSION_ACCESS_{name}", raising=False)
    assert serve.session_listener(Page, "127.0.0.1", 8080) is None
    monkeypatch.setenv("DOCKYARD_SESSION_ACCESS_PORT", "8081")
    with pytest.raises(ValueError):
        serve.session_listener(Page, "127.0.0.1", 8080)
