"""One exclusive daytime H generation lane; inherited through exec."""
import fcntl, os
from pathlib import Path

def acquire(row):
    out = Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/J')
    assert row.resolve().parent == out and (row.name.startswith('J-placeonly-') or row.name.startswith('Jprep-place-'))
    fd = os.open(out / '.generation.lock', os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.set_inheritable(fd, True)
    return fd
