"""What do existing grasp corrections teach from 20 to 50 mm beside the grasp at 15 to 50 mm over it? From the files, no simulation. usage: beside_coverage.py OUT.json

Every grasp correction of the big collection (ec55dedf56f8) and the crowded from-rest set. At the decision: hand against the place where it closes. Every later camera frame before the closing that lies in the same zone also teaches it, moving;
both are counted. In view: 150 pixels of the piece at that frame (frames files of turned_blind.py: seen no later than it). Jaws shut: told below SHUT. Close neighbour: another piece within 8 mm of the told one, not above or below it only.
"""
from collections import Counter, defaultdict
import functools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

import continue_commands as commands
import place_error
from look_first_replan import with_engine
from so101 import arm_planner as planner
from so101.grasp_continuation import SHUT

E, SIDE, HIGH, NEAR = Path('/mnt/data/lego-planner-takeover'), (20, 50), (15, 50), .008


def close_neighbour(scene, target):
    own, others = scene.clouds[target], scene.others(target)
    low, high = own[:, 2].min(), own[:, 2].max()
    others = others[(others[:, 2] > low + .003) & (others[:, 2] < high + .02)]
    return bool(len(others) and cKDTree(others).query(own, distance_upper_bound=NEAR)[0].min() < NEAR)


def main():
    place_error.begin(E / 'data')
    arm = place_error.ARM
    load = with_engine(functools.partial(commands.load_trajectory, piles=E / 'data/piles', robots=E / 'data/robot'))
    frames = {}
    for path in ('ec55dedf56f8', 'grasp-from-rest-crowded-20261226'):
        frames.update(json.loads((E / f'results/in-picture/blind/frames-{path}.json').read_text()))
    jobs = [job for job in json.loads((E / 'work/audit/blind/jobs.json').read_text()) if job['id'] in frames and (job['store'].startswith('ec55') or 'crowded' in job['store'])]
    rows, passing, teaching = [], Counter(), 0
    for job in jobs:
        frame = frames[job['id']]
        if frame['closes'] is None:
            continue
        folder = Path(job['folder'])
        with np.load(folder / 'motion.npz') as file:
            joints, times, told = file['joint_positions_rad'].astype(float), file['time_s'], file['requested_joint_targets_rad'][:, 5]
        first, last = frame['start'], frame['closes']
        hands = np.array([arm.site(q)[:3] for q in joints[[*range(first, last, 3), last]]])
        side, high = np.linalg.norm(hands[:-1, :2] - hands[-1, :2], axis=1) * 1e3, (hands[:-1, 2] - hands[-1, 2]) * 1e3
        zone = (side >= SIDE[0]) & (side < SIDE[1]) & (high >= HIGH[0]) & (high < HIGH[1])
        passing[job['set']] += int(zone.sum()) * 3
        teaching += bool(zone.any())
        if len(zone) and zone[0]:
            shut = told[max(0, round(float(times[first]) / .002) - 1)] < SHUT
            rows.append(dict(id=job['id'], set=job['set'], folder=str(folder), shut=bool(shut), seen=frame['seen'] is not None and frame['seen'] <= first, side=float(side[0]), high=float(high[0]), turn=frame['turn'], closes_s=float(times[last] - times[first])))
    print(f'{len(jobs)} grasps; pass through the zone {teaching}, {sum(passing.values())} camera frames; START in it {len(rows)}')
    for row in rows:
        recording = load(Path(row['folder']))
        scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][frames[row['id']]['start']].astype(float), recording.static_boxes)
        row.update(pieces=len(recording.pile.part_bytes), pile=recording.doc['pile_id'], target=recording.command['target_index'], close=close_neighbour(scene, recording.command['target_index']))
    Path(sys.argv[1]).write_text(json.dumps(rows))
    share = lambda test: f'{sum(map(test, rows))} ({np.mean(list(map(test, rows))):.0%})'
    print('piles', len({r['pile'] for r in rows}), 'pieces', len({(r['pile'], r['target']) for r in rows}))
    print('in view', share(lambda r: r['seen']), '| not in view', share(lambda r: not r['seen']), '| jaws shut', share(lambda r: r['shut']), '| 40+ pieces', share(lambda r: r['pieces'] >= 40), '| 80+', share(lambda r: r['pieces'] >= 80), '| close neighbour', share(lambda r: r['close']))
    print('40+ and close neighbour', share(lambda r: r['pieces'] >= 40 and r['close']), '| 40+, shut', share(lambda r: r['pieces'] >= 40 and r['shut']), '| 40+, not in view', share(lambda r: r['pieces'] >= 40 and not r['seen']), '| up to 3 degrees to turn', share(lambda r: abs(r['turn']) <= 3), '| 15 or more', share(lambda r: abs(r['turn']) >= 15))
    print('closes after s', np.percentile([r['closes_s'] for r in rows], [10, 50, 90]).round(1).tolist())
    groups = defaultdict(list)
    for row in rows:
        groups[row['set']].append(row)
    for name, some in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"  {name:<52} {len(some):>5}  40+ {sum(r['pieces'] >= 40 for r in some):>4}  shut {sum(r['shut'] for r in some):>4}  not in view {sum(not r['seen'] for r in some):>4}")


if __name__ == '__main__':
    main()
