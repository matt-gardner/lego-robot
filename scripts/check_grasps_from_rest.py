"""The standing check of a policy's grasps from rest: how near, turned right, would closing have worked, succeeded.

usage: check_grasps_from_rest.py DATA OUT ATTEMPTS [ATTEMPTS ...] [--processes 14]

Runs turned_near_piece.py (geometry) and closing_there.py (engine) on each folder of attempts with ``motion`` and adds them
up. OUT keeps both results a folder; what is there is not made again. Only counts, so evaluation attempts may be checked.

An attempt that never comes within 40 mm of the piece counts as not near, not turned right and not closable. For 012363:
100 from rest, 23 within 3 mm, 24 turned right (chance 24), 26 closable, 3 succeeded.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).parent
RIGHT, NEAR = 15, 3  # Degrees, millimetres.


def before_closing(looks):
    """The looks near the piece with open jaws, until the jaws were first told to close."""
    near = []
    for look in looks:
        if not look['open'] and near:
            break
        if look['open'] and 'turn' in look:
            near.append(look)
    return near


def count(turned, closing):
    """One row for each attempt of ``closing``, which holds only those from rest."""
    looks, rows = {row['name']: row for row in turned}, []
    for row in closing:
        if 'error' in row or 'error' in looks[row['name']]:
            rows.append(None)
            continue
        near = before_closing(looks[row['name']]['looks'])
        rows.append(dict(success=bool(row['success']), near=any(look['mm'] < NEAR for look in row['tried']), closable=any(look['works'] for look in row['tried']),
                         right=bool(near) and near[-1]['turn'] < RIGHT,
                         chance=min(1., RIGHT / (2 * near[-1]['chance'])) if near else 0.))  # Fitting ways lie evenly spaced, four times the mean apart.
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=14)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, weights = [], set()
    for folder in args.attempts:
        turned, closing = args.out / f'{folder.name}.json', args.out / f'closing-{folder.name}.json'
        if not turned.exists():
            subprocess.run([sys.executable, HERE / 'turned_near_piece.py', args.data, folder, turned, '--processes', str(args.processes)], check=True)
        if not closing.exists():
            subprocess.run([sys.executable, HERE / 'closing_there.py', args.data, folder, turned, closing, '--processes', str(args.processes)], check=True)
        rows += count(json.loads(turned.read_text()), json.loads(closing.read_text()))
        weights |= {json.loads(line)['weights']['name'] for line in (folder / 'attempts.jsonl').read_text().splitlines()}
    good = [row for row in rows if row]
    total = lambda key: int(np.sum([row[key] for row in good]))
    report = dict(weights=sorted(weights), from_rest=len(good), not_studied=len(rows) - len(good), within_3_mm=total('near'), closing_would_have_worked=total('closable'), turned_right=total('right'),
                  turned_right_by_chance=round(float(np.sum([row['chance'] for row in good])), 1), succeeded=total('success'))
    (args.out / 'check.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
