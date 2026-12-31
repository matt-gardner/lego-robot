"""The way to the model through a folder that both sides see, where its process cannot reach the server over HTTP.

    job-ID.npz      from here, one at a time; an older one is removed when nobody waits for it any more
    answer-ID.npz   from the model's side; both files are removed once it is read
    status.json     from the model's side, renewed at least every 20 s: what POST worker/status takes
    wanted.json     from here, renewed every few seconds: ``at``, now, and ``idle_s`` since the person's last click

The .npz files are messages as in so101.exchange. Every file is written under another name and then renamed.
Whoever can write to the folder can answer for the model, so only the two sides may see it.
"""
import json
import os
from pathlib import Path
import threading
import time
import traceback

RENEW = 3.  # Seconds between two wanted.json.


class FolderBridge:
    """Carries messages between ``worker``, the server's one job, and ``folder``."""

    def __init__(self, worker, folder):
        self.worker, self.folder = worker, Path(folder)
        self.offered, self.status, self.renewed = None, None, 0.
        self._clear('job-*.npz')  # From a process before this one.

    def _write(self, name, content):
        partial = self.folder / f'.{name}.partial'
        partial.write_bytes(content)
        os.replace(partial, self.folder / name)

    def _clear(self, pattern):
        for path in self.folder.glob(pattern):
            path.unlink(missing_ok=True)

    def step(self, wait=.5):
        """One round. Returns whether anything was done."""
        job, idle = self.worker.offer(0. if self.offered else wait)
        did = False
        if (ident := job[0] if job else None) != self.offered:
            self._clear('job-*.npz')
            if job:
                self._write(f'job-{ident}.npz', job[1])
            self.offered, did = ident, True
        for path in self.folder.glob('answer-*.npz'):
            if path.stem == f'answer-{self.offered}':
                self.worker.deliver(path.read_bytes())
                self._clear('job-*.npz')  # Before the answer goes: a job without one would be done twice.
                self.offered = None
            path.unlink(missing_ok=True)
            did = True
        try:
            stamp = (self.folder / 'status.json').stat().st_mtime_ns
            if stamp != self.status:
                told = json.loads((self.folder / 'status.json').read_bytes())
                if self.status is not None or time.time() - stamp / 1e9 < 40:  # One left over from long ago says nothing.
                    self.worker.tell(told)
                self.status = stamp
        except (OSError, ValueError):
            pass  # Not there yet, or being replaced.
        if time.monotonic() - self.renewed > RENEW:
            self._write('wanted.json', json.dumps(dict(at=time.time(), idle_s=round(idle, 1))).encode())
            self.renewed = time.monotonic()
        return did

    def run(self):
        """For ever; the shared folder may hesitate, so an error only makes it try again."""
        while True:
            try:
                if not self.step():
                    time.sleep(.02)
            except Exception:
                traceback.print_exc()
                self.offered = None  # Write the job again.
                time.sleep(2)

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
