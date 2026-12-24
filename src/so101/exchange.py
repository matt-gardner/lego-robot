"""Messages between two processes that share only a folder. Each is one .npz file, renamed into place when complete.

On a folder shared between machines a file operation can fail although it was done, or although the file is there:
after thousands of messages a rename was answered with "no such file". So every step is checked and tried again.
"""
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np

TRIES = 8  # With growing pauses, about five seconds in all.


def _again(step):
    """Try ``step`` until it returns, with pauses between; the last error is raised."""
    for attempt in range(TRIES):
        try:
            return step()
        except (OSError, EOFError, ValueError, zipfile.BadZipFile):
            if attempt == TRIES - 1:
                raise
            time.sleep(.02 * 2 ** attempt)


def send(folder, name, info=None, **arrays):
    folder = Path(folder)
    partial, target = folder / f'.{name}.{os.getpid()}.partial', folder / f'{name}.npz'

    def deliver():
        with partial.open('wb') as file:
            np.savez(file, info=np.array(json.dumps(info or {})), **arrays)
        try:
            partial.rename(target)
        except FileNotFoundError:
            if not target.exists():
                raise

    _again(deliver)


def load(path):
    """``(info, arrays)`` of a message that is there, leaving it in place."""
    def read():
        with np.load(path, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}

    arrays = _again(read)
    return json.loads(str(arrays.pop('info'))), arrays


def remove(path):
    def unlink():
        try:
            path.unlink()
        except FileNotFoundError:
            if path.exists():
                raise

    _again(unlink)


def receive(folder, name, timeout=600., poll=.01):
    """Wait for a message, then remove it. Returns ``(info, arrays)``."""
    path, deadline = Path(folder) / f'{name}.npz', time.monotonic() + timeout
    while not path.exists():
        if (Path(folder) / 'STOP').exists():
            raise RuntimeError(f'the other side stopped while {name} was expected')
        if time.monotonic() > deadline:
            raise TimeoutError(f'no {name} within {timeout:.0f} s')
        time.sleep(poll)
    message = load(path)
    remove(path)
    return message
