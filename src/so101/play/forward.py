"""Puts the play page below another server without tying the two together: its own process, requests forwarded to it.

If the play process dies it is started again after a pause; until then its pages say so and nothing else is affected.
When memory runs short, the kernel is asked to end it before anything else in the container.
"""
import http.client
import subprocess
import sys
import threading
import time

PASSED_ON = ('Content-Type', 'Accept-Encoding')
TIMEOUT = 40.  # Seconds. The page's longest request waits 20 for news; the physics may be busy a while on top.
BIGGEST = 1 << 20  # Bytes of a request; the page sends clicks.


def _yield_first():
    """In the new process: a little lower priority, and first to go when memory is short."""
    import os

    os.nice(1)
    with open('/proc/self/oom_score_adj', 'w') as file:
        file.write('900')


def keep_running(workspace, port, *options):
    """Start the play process and start it again whenever it ends, with pauses that grow up to a minute."""
    def watch():
        pause = 2.
        while True:
            began = time.monotonic()
            try:
                code = subprocess.run([sys.executable, '-m', 'so101.play', str(workspace), '--port', str(port), *options], preexec_fn=_yield_first).returncode
            except OSError as error:
                code = error
            pause = 2. if time.monotonic() - began > 600 else min(60., pause * 2)
            print(f'play page ended ({code}); again in {pause:.0f} s', flush=True)
            time.sleep(pause)

    threading.Thread(target=watch, daemon=True).start()


def forward(handler, path, port):
    """Answer the request in ``handler`` with what the play process says at ``path``."""
    try:
        length = int(handler.headers.get('Content-Length') or 0)
    except ValueError:
        length = -1
    if not 0 <= length <= BIGGEST:
        handler.close_connection = True
        return handler.send_error(413)
    body = handler.rfile.read(length) if length else None
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=TIMEOUT)
    try:
        connection.request(handler.command, path, body, {name: handler.headers[name] for name in PASSED_ON if handler.headers.get(name)})
        answer = connection.getresponse()
        content = answer.read()
        status, headers = answer.status, [(name, value) for name, value in answer.getheaders() if name.lower() not in ('connection', 'content-length', 'date', 'server', 'transfer-encoding')]
    except (OSError, http.client.HTTPException):
        status, content = 503, b'{"refused": "The simulator is starting. Try again in a few seconds."}'
        headers = [('Content-Type', 'application/json'), ('Cache-Control', 'no-store')]
        if 'text/html' in handler.headers.get('Accept', ''):
            headers = [('Content-Type', 'text/html; charset=utf-8'), ('Cache-Control', 'no-store'), ('Refresh', '3')]
            content = b'<!doctype html><title>Try the robot</title><p style="font:16px system-ui;margin:3em">The simulator is starting. This page tries again by itself.'
    finally:
        connection.close()
    handler.send_response(status)
    for name, value in headers:
        handler.send_header(name, value)
    handler.send_header('Content-Length', str(len(content)))
    try:
        handler.end_headers()
        if handler.command != 'HEAD':
            handler.wfile.write(content)
    except (BrokenPipeError, ConnectionResetError):  # The page was closed while it waited for news.
        handler.close_connection = True


def below(handler_class, base, port):
    """Let ``handler_class`` serve the play page at ``base``/play/ and leave all its other routes alone."""
    plain = {name: getattr(handler_class, name, None) for name in ('do_GET', 'do_HEAD', 'do_POST')}

    def route(name):
        def answer(self):
            path = self.path.removeprefix(base) if self.path.startswith(base + '/') else self.path
            if path.startswith('/play/'):
                return forward(self, path.removeprefix('/play'), port)
            if path.split('?', 1)[0] == '/play' and name != 'do_POST':
                self.send_response(302)
                self.send_header('Location', f'{base}/play/')
                self.send_header('Content-Length', '0')
                return self.end_headers()
            return plain[name](self) if plain[name] else self.send_error(501, f'Unsupported method ({self.command!r})')

        return answer

    for name in plain:
        setattr(handler_class, name, route(name))
