"""Memory of my processes every 2 s: total of the container, the largest processes, and what they run. usage: memory.py SECONDS OUT"""
import os, sys, time
from collections import defaultdict
from pathlib import Path

ends, out = time.time() + float(sys.argv[1]), open(sys.argv[2], 'a')


def rows():
    for path in Path('/proc').glob('[0-9]*'):
        try:
            words = (path / 'cmdline').read_bytes().split(b'\0')
            text = dict(line.split(':', 1) for line in (path / 'status').read_text().splitlines())
            yield int(path.name), int(text['PPid']), int(text.get('RssAnon', '0 kB').split()[0]) / 1024, b'spawn_main' in b' '.join(words), b' '.join(words)[:200].decode(errors='replace')
        except (OSError, ValueError, KeyError):
            pass


peak = defaultdict(float)
while time.time() < ends:
    now = {row[0]: row for row in rows()}
    whole = int(Path('/sys/fs/cgroup/memory.current').read_text()) / 2 ** 20
    anon = int(next(line.split()[1] for line in open('/sys/fs/cgroup/memory.stat') if line.startswith('anon '))) / 2 ** 20
    top = sorted(now.values(), key=lambda row: -row[2])[:4]

    def job(row):  # The program above the worker.
        for _ in range(4):
            if 'experiments/planner_takeover/' in row[4]:
                return row[4].split('experiments/planner_takeover/')[1].split()[0] + (' panel' if 'EVALUATION' in row[4] else '')
            if row[1] not in now:
                break
            row = now[row[1]]
        return row[4][:40]
    for row in now.values():
        if row[3]:
            peak[job(row)] = max(peak[job(row)], row[2])
    print(time.strftime('%H:%M:%S'), f'current {whole:.0f} anon {anon:.0f} MB, {sum(row[3] for row in now.values())} workers and copies |', '; '.join(f'{row[0]} {row[2]:.0f} {job(row)}' for row in top), file=out, flush=True)
    time.sleep(2)
print('peak of one process', {key: round(value) for key, value in peak.items()}, file=out, flush=True)
