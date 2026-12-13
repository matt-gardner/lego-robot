"""Studio entrypoint for the LEGO dashboard (so101.rl_dashboard).

The host data folder is mounted read/write at /data/workspace, which mirrors the
legacy WorkingDirectory: outputs/ (training runs and .data-browser-playback cache)
and lego-canonical/ (catalog pieces and the bucket dashboard store). Publishers
keep writing on the host.

The Studio router strips /lego-robot; the dashboard expects its base path, so the
handler puts it back before routing. Links it renders keep the /lego-robot prefix.
"""
import os
import sys
from pathlib import Path

from so101 import rl_dashboard

BASE = "/lego-robot"
WORKSPACE = Path(os.environ.get("LEGO_WORKSPACE", "/data/workspace"))


def main() -> None:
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
