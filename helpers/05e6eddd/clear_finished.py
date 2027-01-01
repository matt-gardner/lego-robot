"""clear_finished.py [--do]   Deletes, one at a time, the folders of results/finished-05e6eddd.tsv that a2941810 confirmed on 1 January 2027; a line each in results/clean-up-done.txt. Waits while somebody uses the page.

Links inside a folder are removed, never what they lead to. Without --do it only says what it would do.
"""
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

B = Path('/mnt/data/lego-planner-takeover')
O, LOG = B / 'other-commands', B / 'results/clean-up-done.txt'
WANTED = Path('/mnt/dockyard/lego-robot-data/play/worker/wanted.json')
KEEP = {'practice-2', 'practice-4', 'crowd-1', 'crowd-2'}


def quiet():
    """Whether nobody has used the page for two minutes. If that cannot be told, somebody may."""
    try:
        told = json.loads(WANTED.read_text())
        return told['idle_s'] + max(0., time.time() - WANTED.stat().st_mtime) >= 120
    except (OSError, ValueError, KeyError, TypeError):
        return False


def size(folder):
    return sum(os.lstat(os.path.join(at, name)).st_blocks * 512 for at, _, files in os.walk(folder) for name in files)


drawn = (B / 'results/draw-reads-0101.tsv').read_text().split()
rows = [line.split('\t') for line in (B / 'results/finished-05e6eddd.tsv').read_text().splitlines()[1:]]
total = 0
for part, name, mb, _ in rows:
    folder = O / name
    if name in KEEP or f'planner/other-commands/{name}' in drawn:
        print('kept', name)
        continue
    if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != O.resolve():
        print('not a folder there', name)
        continue
    if '--do' not in sys.argv:
        print('would delete', part, name, mb, 'MB')
        continue
    while not quiet():
        time.sleep(15)
    had = size(folder)
    for child in sorted(folder.iterdir()):  # In parts, so that it can stop for the page within a large one.
        while not quiet():
            time.sleep(15)
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    folder.rmdir()
    total += had
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} deleted other-commands/{name} ({had / 1e6:.0f} MB; 05e6eddd; Matt's yes of 18:02Z, confirmed by a2941810)"
    with LOG.open('a') as file:
        file.write(line + '\n')
    print(line, flush=True)
print('freed', round(total / 1e9, 2), 'GB')
