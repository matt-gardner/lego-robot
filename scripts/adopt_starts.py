"""Take the starts an older server has prepared into the cache of a new one.

usage: adopt_starts.py DATA CACHE STARTS.json [STARTS.json ...] -- STORE [STORE ...]

STORE is a server's private folder with ``NAME.start`` files; the lists say what each name was made from. Every file is opened
and compared with its list entry before it is taken; the older server keeps its own.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import serve_episodes as server
from so101 import arm_planner as planner, demo_recorder


def main():
    cut = sys.argv.index('--')
    data, cache, *lists = map(Path, sys.argv[1:cut])
    demo_recorder.engine(wheels=data / 'engine')
    arm, args = planner.Arm(str(data / 'robot' / server.ROBOT)), argparse.Namespace(cache=cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = {row['name']: row for path in lists for row in json.loads(path.read_text())}
    taken, wrong = 0, []
    for store in map(Path, sys.argv[cut + 1:]):
        for path in sorted(store.glob('*.start')):
            row = rows.get(path.stem)
            if row is None:
                wrong.append(f'{path.stem}: in no list')
                continue
            info = dict(trajectory=row['trajectory'], late=row['late'], limit_s=None)
            with path.open('rb') as file:
                start = server.ArmUnpickler(file, arm).load()
            limit = round(max(1.5 * start.late['remaining_s'], 5.) / server.DT)
            alike = all(start.late[key] == value for key, value in row['late'].items()) and start.trial.command == row['command'] and start.trial.demo.target == row['target'] and abs(start.trial.last_tick - start.late['tick'] - limit) <= 1
            if not alike:
                wrong.append(f'{path.stem}: does not fit its list entry')
                continue
            kept = server.kept_start(args, info)
            if not kept.exists():
                os.link(path, kept)
                taken += 1
    print(taken, 'taken;', len(wrong), 'left out', wrong[:5])


if __name__ == '__main__':
    main()
