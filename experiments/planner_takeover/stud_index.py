"""Which unpiled states show studs or tubes best: FOLDER/studs.json, renewed every few minutes as long as states are being made.

usage: stud_index.py DATA FOLDER [--every 600] [--until FILE]

A row for every state, best first: file, pile, round, place, ``studs`` and ``tubes``: pieces listed in ``grasps`` that are 14 to 45 mm long,
lie within 30 cm of the robot, and have their studs, or the tubes of their underside, pointing up within 15 degrees. First round 1 to 3
of different piles in turn: the best state of each pile, then the second best of each.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from so101 import arm_planner as planner
from so101.pile_state import load_pile

SIZE, NEAR, UPRIGHT = (.014, .045), .30, np.cos(np.radians(15))
STUD = .0020, .0028  # Metres, radius.


def knobs(raw):
    """Whether a part has studs on its upper side, and tubes on its lower one."""
    shapes, turned = json.loads(raw)['shapes'], lambda shape: abs(planner.rotation(shape['pose']['quat'])[2, 2])
    studs = [s for s in shapes if s['kind'] == 'cylinder' and STUD[0] <= s['radius_m'] <= STUD[1] and turned(s) > .99]
    top = max((planner.surface_points(raw)[:, 2].max(),))
    return any(top - s['pose']['xyz'][2] < .0025 for s in studs), any(s['kind'] == 'annular_tube' and turned(s) > .99 for s in shapes)


def row(data, path, known):
    with np.load(path) as file:
        poses, info = file['poses'], json.loads(str(file['info']))
    pile, studs, tubes = load_pile(data / 'piles' / info['pile_id']), [], []
    for i in map(int, info['grasps']):
        raw = pile.part_bytes[i]
        if raw not in known:
            known[raw] = knobs(raw), float(np.ptp(planner.surface_points(raw), axis=0).max())
        (stud, tube), size = known[raw]
        middle = planner.resting_centre(raw, poses[i])
        if not SIZE[0] <= size <= SIZE[1] or np.hypot(*middle[:2]) > NEAR:
            continue
        up = planner.rotation(poses[i, 3:])[2, 2]
        if stud and up > UPRIGHT:
            studs.append(i)
        elif tube and up < -UPRIGHT:
            tubes.append(i)
    return dict(file=path.name, pile=info['pile_id'], place=info['place'], round=info['round'], studs=studs, tubes=tubes)


def ranked(rows):
    """Best first, but the best state of every pile before the second best of any."""
    count, turn, seen = lambda r: len(r['studs']) + len(r['tubes']), {}, {}
    for r in sorted(rows, key=lambda r: (-count(r), r['round'], r['file'])):
        turn[r['file']] = seen[r['pile']] = seen.get(r['pile'], -1) + 1
    return sorted(rows, key=lambda r: (turn[r['file']], -count(r), r['file']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--every', type=float, default=600.)
    parser.add_argument('--until', type=Path, help='stop after the round in which this file is there')
    args = parser.parse_args()
    known, rows = {}, {}
    while True:
        last = args.until is None or args.until.exists()
        for path in sorted(args.folder.glob('*.npz')):
            stamp = path.stat().st_mtime_ns
            if path.name not in rows or rows[path.name][0] != stamp:
                rows[path.name] = stamp, row(args.data, path, known)
        part = args.folder / 'studs.part'
        part.write_text('[\n' + ',\n'.join(json.dumps(r) for r in ranked([r for _, r in rows.values()])) + '\n]\n')
        part.rename(args.folder / 'studs.json')
        if last:
            return
        time.sleep(args.every)


if __name__ == '__main__':
    main()
