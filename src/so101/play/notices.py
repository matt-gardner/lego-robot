"""Messages from the play page to the Dockyard session that looks after it: one for every simulation that ends.

The play process leaves each message as a file (``leave``). The app's main process, the only one that knows the
credentials Studio gives it, sends them oldest first (``Sender``) and deletes a file once Dockyard has accepted it.
Each message has a number that only ever grows; it is kept beside the files and survives a new release. A message is
sent again with the same number until it is accepted, so it arrives once. Studio decides who receives it.
"""
import base64
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import tempfile
import threading

APP = 'lego-robot'
HOST, PORT, PATH = 'notice-ingress.invalid', 18443, f'/dockyard/api/studio/message-sources/{APP}'
SECRETS = ('DOCKYARD_NOTICE_URL', 'DOCKYARD_NOTICE_TOKEN', 'NOTICE_PRODUCER_TLS_EPOCH', 'NOTICE_PRODUCER_CERT_B64', 'NOTICE_PRODUCER_KEY_B64', 'NOTICE_PRODUCER_SERVER_CA_B64')
LONGEST = 1500  # Characters. Dockyard takes 2,000, and 8 KiB with the JSON around them.


def _write(path, value):
    """Whole or not at all, also if the power fails."""
    temporary = path.with_name(f'.{path.name}')
    with temporary.open('w') as file:
        json.dump(value, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def leave(folder, name, message):
    """Leave one message to be sent. Names sort by time."""
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / f'{name}.json', dict(message=message[:LONGEST]))


def told(play, model, weights, pile, command, target, piece, ended, trouble):
    """What the session is told of one simulation: who tried what, and how it ended."""
    who = 'the planner' if model == 'planner' else f'the model ({model}: {weights})'
    result = 'BROKEN OFF' if ended is None else 'SUCCEEDED' if ended['success'] else 'FAILED'
    return (f"Simulation {play} ended: {result}. {who[0].upper()}{who[1:]} was told to {command} piece {target} ({piece}) on {pile}. "
            f"{trouble if ended is None else ended['reason']} {'Nothing was kept.' if ended is None else f'Recording: play/plays/{play}'}")


def take_secrets(env):
    """Studio's credentials, removed from ``env`` so that no process started later has them."""
    return {name: env.pop(name) for name in SECRETS if name in env}


def relay(secrets):
    """The function that sends one numbered message and returns the HTTP status; None if Studio gave no credentials."""
    if not secrets.get('DOCKYARD_NOTICE_TOKEN'):
        return None
    token = secrets['DOCKYARD_NOTICE_TOKEN']
    if secrets.get('DOCKYARD_NOTICE_URL') != f'https://{HOST}:{PORT}{PATH}' or not re.fullmatch(r'[A-Za-z0-9_-]{43}', token):
        raise ValueError('Unexpected notice settings')
    pem = {name: base64.b64decode(secrets[f'NOTICE_PRODUCER_{name}_B64'], validate=True) for name in ('CERT', 'KEY', 'SERVER_CA')}
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_verify_locations(cadata=pem['SERVER_CA'].decode('ascii'))
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:  # The ssl module reads these from files only; this folder is memory, for its user alone.
        cert, key = Path(folder) / 'cert', Path(folder) / 'key'
        cert.write_bytes(pem['CERT'])
        key.write_bytes(pem['KEY'])
        context.load_cert_chain(cert, key)

    def post(number, message):
        body = json.dumps(dict(sequence=number, message=message)).encode()
        with closing(http.client.HTTPSConnection(HOST, PORT, context=context, timeout=7)) as connection:  # Follows no redirects and uses no proxy.
            connection.request('POST', PATH, body, {'Content-Type': 'application/json', 'Authorization': f'Bearer {token}'})
            return connection.getresponse().status

    return post


class Sender:
    def __init__(self, folder, post):
        self.folder, self.post, self.last = folder, post, folder / 'last-number'

    def one(self):
        """Send the oldest message. Returns None if there is none, else the HTTP status."""
        path = min(self.folder.glob('[0-9]*.json'), default=None)
        if path is None:
            return None
        notice = json.loads(path.read_text())
        if 'number' not in notice:
            number = 1 + (json.loads(self.last.read_text()) if self.last.exists() else 0)
            _write(self.last, number)  # First, so that no number is ever used twice; a gap does no harm.
            notice['number'] = number
            _write(path, notice)
        status = self.post(notice['number'], notice['message'])
        if status == 202:
            path.unlink()
        return status

    def run(self, wait=threading.Event().wait):
        pause = 1.
        while True:
            try:
                status = self.one()
            except (OSError, ValueError, http.client.HTTPException) as error:
                status = type(error).__name__  # The text could name more than belongs in a log.
            if status in (None, 202):
                pause = 1.
                if status is None:
                    wait(.5)
                continue
            print(f'message to Dockyard not accepted yet ({status}); again in {pause:.0f} s', flush=True)
            wait(pause)
            pause = min(60., pause * 2)

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self.run, daemon=True).start()
