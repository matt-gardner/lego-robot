"""Deletes confirmed folders one at a time, logs each, and leaves a note beside the lists in results/ that name recordings in them.

usage: delete_confirmed.py FILE_WITH_PATHS WHY [--do]      paths relative to /mnt/data/lego-planner-takeover; only folders of corrections/, other-commands/*/before-lift and work/
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

E = Path('/mnt/data/lego-planner-takeover')
PLAYS = Path('/mnt/dockyard/lego-robot-data/play/plays')
paths, why = [line.strip() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()], sys.argv[2]
for path in paths:
    assert re.fullmatch(r'(corrections|work)/[\w.-]+|other-commands/[\w.-]+/before-lift', path) and '..' not in path and 'EVALUATION' not in path, path
    assert not (E / path).is_symlink(), path
    top = E / path if path.startswith(('work', 'corrections')) else (E / path).parent
    assert not list(top.glob('EVALUATION-ONLY*')), path
there = [path for path in paths if (E / path).is_dir()]
named = {}
found = subprocess.run(['nice', '-n', '15', 'grep', '-roE', '--include=*.json', '--include=*.jsonl', '--include=*.txt', r'lego-planner-takeover/(corrections|work|other-commands)/[A-Za-z0-9_.-]+(/before-lift)?', 'results'], cwd=E, capture_output=True, text=True).stdout
for line in set(found.splitlines()):
    file, name = line.split(':', 1)
    name = name.removeprefix('lego-planner-takeover/')
    if name in there and file.count('/') > 1:
        named.setdefault('/'.join(file.split('/')[:2]), set()).add(name)
print(len(there), 'of', len(paths), 'are there; result folders that name them:', len(named))
total = 0
for path in there:
    if not (E / path).is_dir():
        print(path, 'has gone meanwhile, not by this script')
        continue
    size = int((subprocess.run(['du', '-sm', str(E / path)], capture_output=True, text=True).stdout.split() or [0])[0])
    total += size
    if '--do' in sys.argv:
        while time.time() - max((p.stat().st_mtime for p in PLAYS.iterdir()), default=0) < 300:  # Matt plays.
            time.sleep(20)
        shutil.rmtree(E / path)
        with (E / 'results/clean-up-done.txt').open('a') as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} {E / path}: {why}; {size} MB (21f1f7ff; yes of Matt 1 Jan 18:02Z)\n")
if '--do' in sys.argv:
    for folder, names in named.items():
        with (E / folder / 'RECORDINGS-GONE.txt').open('a') as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime())}Z: lists here name recordings in folders that are deleted now: {', '.join(sorted(names))}. The lists and figures stay as they were.\n")
print('deleted' if '--do' in sys.argv else 'would delete', round(total / 1000, 2), 'GB')
