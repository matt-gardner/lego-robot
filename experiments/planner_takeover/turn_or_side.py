"""Is a wrong turn a misjudged lie, or a clean aim at a side that does not fit? usage: turn_or_side.py DATA FIRST_ERROR.jsonl OUT.json NAME=FOLDER ...

For the rows of first_error.py, whole grasps with a closing: the hand at the first closing and the plan when the piece was first in view, against the nearest direction in which jaws can lie on the piece's faces AT ALL
(``any``: headings of ``nearest_grasps`` with a site within 30 mm, whatever stands beside), next to ``turn``, against the nearest one that FITS.
any small, turn large    it aims at a side cleanly, but one where the hand does not fit
any large                it does not aim along the piece's faces
A square piece has a face every 90 degrees, so ``any`` is at most 45; a hand turned at random gives 22.5 in the middle (0 to 45 evenly).
"""
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way


def main():
    data, folders = Path(sys.argv[1]), dict(item.split('=', 1) for item in sys.argv[4:])
    place_error.begin(data)
    arm, out = place_error.ARM, []
    lines = {(name, line['attempt']): line for name, folder in folders.items() for line in map(json.loads, (Path(folder) / 'attempts.jsonl').read_text().splitlines())}
    for row in map(json.loads, Path(sys.argv[2]).read_text().splitlines()):
        if 'error' in row or not row['closings'] or row['run'] not in folders:
            continue
        line, folder = lines[row['run'], row['attempt']], Path(folders[row['run']])
        recording = load_trajectory(data / 'trajectories' / line['trajectory'], piles=data / 'piles', robots=data / 'robot')
        with np.load(folder / 'motion' / f"{row['attempt']}.npz") as motion, np.load(folder / 'decisions' / f"{row['attempt']}.npz") as plans:
            times, poses, joints, starts, ways = motion['time_s'], motion['body_poses_xyz_wxyz'].astype(float), motion['tick_joint_positions_rad'].astype(float), plans['time_s'], plans['plan_rad'].astype(float)
        first = round(float(starts[0]) / DT)
        sees = next((look for look in row['looks'] if look['pixels'] >= 150), None)
        ends = {'close': (first + round(row['first_close'] / DT), None)}
        if sees:
            ends['seen'] = round(float(starts[sees['k']]) / DT), ways[sees['k']][-1 if sees['shuts'] is None else sees['shuts']]
        found = {}
        for name, (tick, q) in ends.items():
            q, now = joints[tick] if q is None else q, poses[min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))]
            hand = arm.site(q)
            options = [option for option in grasping.nearest_grasps(arm, planner.Scene(recording.pile.part_bytes, now, recording.static_boxes), row['target'], hand, q) if np.linalg.norm(option[1] - hand[:3]) < .03]
            found[name] = round(float(np.degrees(min(between(closing_way(planner.rotation(hand[3:])), closing_way(option[2])) for option in options))), 1) if options else None
        out.append(dict(run=row['run'], attempt=row['attempt'], success=row['success'], any=found, turn=row['close'] and abs(row['close']['turn']), turn_seen=sees and sees['aim'] and abs(sees['aim']['turn']), level=row['close'] and row['close']['level'], high=row['close'] and row['close']['high']))
    Path(sys.argv[3]).write_text(json.dumps(out))
    q = lambda values: '/'.join(f'{v:.0f}' for v in np.percentile(values, [25, 50, 75])) if len(values) else '-'
    for good in (True, False):
        some = [row for row in out if row['success'] == good]
        for name, turn in (('seen', 'turn_seen'), ('close', 'turn')):
            pairs = [(row['any'].get(name), row[turn]) for row in some if row['any'].get(name) is not None and row[turn] is not None]
            print('succeeded' if good else 'failed', name, len(pairs), 'against any side', q([a for a, _ in pairs]), ', against one that fits', q([b for _, b in pairs]), f"; any up to 10 degrees {np.mean([a <= 10 for a, _ in pairs]):.0%}, of the fits {np.mean([b <= 10 for _, b in pairs]):.0%}, clean aim at a blocked side (any <= 10, fits > 20) {np.mean([a <= 10 and b > 20 for a, b in pairs]):.0%}")


if __name__ == '__main__':
    main()
