"""Studio entrypoint for the LEGO dashboard (so101.rl_dashboard).

The host data folder is mounted read/write at /data/workspace, which mirrors the
legacy WorkingDirectory: outputs/ (training runs and .data-browser-playback cache)
and lego-canonical/ (catalog pieces and the bucket dashboard store). Publishers
keep writing on the host.

The Studio router strips /lego-robot; the dashboard expects its base path, so the
handler puts it back before routing. Links it renders keep the /lego-robot prefix.

When Studio enrolls the app for session access, a second listener on
$DOCKYARD_SESSION_ACCESS_PORT gives Dockyard sessions everything a signed-in
browser user gets. The dashboard has no routes that write. Only Studio's router
reaches this listener; it names the granted session and app instance in headers.
The normal listener ignores those headers.

/lego-robot/play/ is the page for trying out the robot (so101.play). It runs as a
process of its own on this container's loopback, so the dashboard does not depend
on it, and both listeners forward to it. Its POST routes move the simulated robot
and keep attempts; it writes only below /data/workspace/play. The process with
the model exchanges messages with it through the folder play/worker there.

Each simulation that ends there is announced to the Dockyard session that Studio
has chosen (so101.play.notices). Only this process knows the credentials.
"""
import os
import re
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from so101 import rl_dashboard
from so101.play import forward, notices

BASE = "/lego-robot"
WORKSPACE = Path(os.environ.get("LEGO_WORKSPACE", "/data/workspace"))
OUTBOX = WORKSPACE / "play" / "notices"  # Outlives releases; the app may write nowhere else.
SESSION = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def granted_handler(handler: type, instance: str) -> type:
    """``handler`` for requests that Studio forwarded for a granted session."""

    class Granted(handler):
        def parse_request(self) -> bool:
            if not super().parse_request():
                return False
            sessions = self.headers.get_all("X-Dockyard-Grant-Session", [])
            if (self.headers.get_all("X-Dockyard-Grant-Instance") != [instance]
                    or len(sessions) != 1 or not SESSION.fullmatch(sessions[0])):
                self.send_error(403, "A Studio session grant is required")
                return False
            return True

    return Granted


def session_listener(handler: type, host: str, port: int) -> ThreadingHTTPServer | None:
    """Start the listener for granted sessions, if Studio provisioned one."""
    instance, private = (os.environ.get(f"DOCKYARD_SESSION_ACCESS_{name}") for name in ("INSTANCE", "PORT"))
    if instance is None and private is None:
        return None
    if not instance or not re.fullmatch(r"[0-9a-f]{32}", instance) or not private or int(private) == port:
        raise ValueError("Invalid Studio session access settings")
    server = ThreadingHTTPServer((host, int(private)), granted_handler(handler, instance))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    post = notices.relay(notices.take_secrets(os.environ))  # Before anything else starts: no other process gets these.
    port = int(os.environ.get("PORT", "8080"))
    server = rl_dashboard.make_server(
        WORKSPACE / "outputs", "0.0.0.0", port, BASE, "",
        WORKSPACE / "lego-canonical" / "pieces",
        WORKSPACE / ".retired-image-browser-empty",
        WORKSPACE / "lego-canonical",
        cache_buckets=True,
    )
    handler = server.RequestHandlerClass
    original = handler.do_GET

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/healthz":
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.path.startswith(BASE + "/") and self.path != BASE:
            self.path = BASE + self.path
        original(self)

    handler.do_GET = do_GET
    play_port = int(os.environ.get("PLAY_PORT", "8091"))
    forward.below(handler, BASE, play_port)
    if post is None:
        print("No credentials for messages to Dockyard; simulations end unannounced", flush=True)
        forward.keep_running(WORKSPACE, play_port)
    else:
        notices.Sender(OUTBOX, post).start()
        forward.keep_running(WORKSPACE, play_port, "--outbox", str(OUTBOX))
    session_listener(handler, "0.0.0.0", port)

    def memory_max() -> str:
        try:
            return Path("/sys/fs/cgroup/memory.max").read_text().strip()
        except OSError:
            return "unknown"

    print(f"LEGO dashboard on :{port}{BASE}/ workspace={WORKSPACE} memory.max={memory_max()}", flush=True)
    sys.stdout.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
