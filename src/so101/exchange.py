"""Messages between two processes that share only a folder. Each is one .npz file, renamed into place when complete."""
import json
import os
from pathlib import Path
import time

import numpy as np


def send(folder, name, info=None, **arrays):
    folder = Path(folder)
    partial = folder / f'.{name}.{os.getpid()}.partial'
    with partial.open('wb') as file:
        np.savez(file, info=np.array(json.dumps(info or {})), **arrays)
    partial.rename(folder / f'{name}.npz')


def receive(folder, name, timeout=600., poll=.01):
    """Wait for a message, then remove it. Returns ``(info, arrays)``."""
    path, deadline = Path(folder) / f'{name}.npz', time.monotonic() + timeout
    while not path.exists():
        if (Path(folder) / 'STOP').exists():
            raise RuntimeError(f'the other side stopped while {name} was expected')
        if time.monotonic() > deadline:
            raise TimeoutError(f'no {name} within {timeout:.0f} s')
        time.sleep(poll)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    path.unlink()
    return json.loads(str(arrays.pop('info'))), arrays
