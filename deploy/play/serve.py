"""Studio entrypoint of `lego-play`, the page for trying out the trained robot (so101.play).

/app/data holds piles, parts and the robot, built into the image. Attempts are kept in /data/plays. Studio's router
strips /lego-play and all links are relative. As in deploy/studio/serve.py, a second listener serves granted Dockyard
sessions what a signed-in browser gets; the normal one ignores the headers that name them.
"""
import os
from pathlib import Path
import re
import threading

from so101.play.server import Play, make_server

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


def main() -> None:
    here, port = Path(__file__).parent, int(os.environ.get("PORT", "8080"))
    token = os.environ.get("PLAY_TOKEN") or (here / "worker-token").read_text().strip()
    store = Path(os.environ.get("PLAY_STORE", "/data/plays"))
    store.mkdir(parents=True, exist_ok=True)
    play = Play(Path(os.environ.get("PLAY_DATA", here / "data")), store)
    server = make_server(play, token, port=port)
    instance, private = (os.environ.get(f"DOCKYARD_SESSION_ACCESS_{name}") for name in ("INSTANCE", "PORT"))
    if instance and private:
        if not re.fullmatch(r"[0-9a-f]{32}", instance) or int(private) == port:
            raise ValueError("Invalid Studio session access settings")
        second = make_server(play, token, port=int(private))
        second.RequestHandlerClass = granted_handler(server.RequestHandlerClass, instance)
        threading.Thread(target=second.serve_forever, daemon=True).start()
    print(f"play page on :{port}, {len(play.piles)} piles, model {'can' if token else 'cannot'} connect", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
