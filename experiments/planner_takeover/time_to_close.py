"""How long until the jaws close, from states near the closing point: corrections against ordinary recordings.

usage: time_to_close.py DATA ROUND_ONE_SHARED MOTION_ROWS OUT. The ordinary grasps are those of compare_motion.py's piles.
A state counts if the hand is within 15 mm of where it stands when closing begins and the jaws have not begun to close.
Of corrections only the decision itself counts, of recordings every camera frame.
"""
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

import compare_motion
from other_targets import reserved_piles

LATER = .3, .8, 1.7  # Seconds.


def rows_of(job):
    folder, kind = job
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        q, phase, told = (file[key] for key in ('tick_joint_positions_rad', 'tick_phase', 'requested_joint_targets_rad'))
    site, correction = compare_motion.ROBOT.site, doc.get('correction')
    first = correction['decision_tick'] if correction else 0
    closing, lifting = (np.flatnonzero(phase == name) for name in ('close', 'lift'))
    closing = closing[closing >= first]
    if not len(closing):
        return []
    close = int(closing[0])
    lift = int(lifting[lifting > close][0])
    at, jaw, order = site(q[close]), np.degrees(q[:, 5]), np.degrees(told[:, 5])
    ticks = [first] if correction else range(close - (close // 17) * 17, close + 1, 17)
    found = []
    for tick in ticks:
        hand = site(q[tick])
        away = float(np.linalg.norm(hand[:3] - at[:3]) * 1e3)
        if away > 15:
            continue
        before = site(q[max(0, tick - 25)])
        plan = lambda s: float(order[min(tick + round(s / .002), len(order) - 1)])
        found.append(dict(kind=kind, folder=folder.name, pile=doc['pile_id'], way=correction['kind'] if correction else 'ordinary', moment=correction['moment'] if correction else 'ordinary', away_mm=away,
                          turn=float(np.degrees(2 * np.arccos(min(1., abs(hand[3:] @ at[3:]))))), speed=float(np.linalg.norm(hand[:3] - before[:3]) / .05 * 1e3), wait_s=(close - tick) * .002, to_lift_s=(lift - tick) * .002,
                          jaw=float(jaw[tick]), jaw_at_close=float(jaw[close]), jaw_shut=float(jaw[lift - 1]), opens=float(jaw[tick:close + 1].max() - jaw[tick]), jaw_told={str(s): plan(s) for s in LATER}))
    return found


if __name__ == '__main__':
    data, shared, _, out = map(Path, sys.argv[1:5])
    jobs = [(f, kind) for name, kind in (('grasp-attempts-20261225', 'attempts'), ('grasp-same-state-20261225', 'groups')) for f in sorted((shared / name / 'trajectories').glob('*/traj_*'))]
    names, _ = reserved_piles(data)
    for pile in sorted({f.parent.name for f, _ in jobs} - set(names)):
        for f in sorted((data / 'trajectories' / pile).glob('traj_*')):
            doc = json.loads((f / 'trajectory.json').read_text())
            if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc.get('sft_exclusion') and doc['source'] == 'scripts/collect_trajectories.py':
                jobs.append((f, 'ordinary'))
    with get_context('spawn').Pool(4, compare_motion.begin, (str(data / 'robot' / compare_motion.ROBOT_FILE),)) as pool:
        rows = [row for part in pool.imap_unordered(rows_of, jobs, chunksize=8) for row in part]
    out.write_text(json.dumps(rows))

    old, new = ([r for r in rows if (r['kind'] == 'ordinary') is side] for side in (True, False))
    print(len(jobs), 'recordings; ordinary frames within 15 mm:', len(old), '; corrections:', len(new), 'of', sum(k != 'ordinary' for _, k in jobs))
    middle = lambda values: '/'.join(f'{v:.2f}' for v in np.percentile(values, [10, 50, 90])) if len(values) else '-'
    print('\nseconds until closing begins, 10/50/90%, by distance; and jaw told 0.8 s later minus jaw now, degrees')
    for low, high in ((0, 2), (2, 5), (5, 10), (10, 15)):
        a = [r for r in old if low <= r['away_mm'] < high]
        print(f'{low}-{high} mm  ordinary n={len(a)} wait {middle([r["wait_s"] for r in a])} jaw {middle([r["jaw_told"]["0.8"] - r["jaw"] for r in a])}')
        for way in ('straight', 'small move', 'back up', 'carry on'):
            b = [r for r in new if low <= r['away_mm'] < high and r['way'] == way]
            if b:
                print(f'          {way:10s} n={len(b)} wait {middle([r["wait_s"] for r in b])} jaw {middle([r["jaw_told"]["0.8"] - r["jaw"] for r in b])} opens first >2 deg {sum(r["opens"] > 2 for r in b)}, more than 2 deg narrower than when closing begins {sum(r["jaw"] < r["jaw_at_close"] - 2 for r in b)}')
    slow = [r for r in new if r['way'] != 'carry on' and r['away_mm'] < 15]
    print('\ncorrections other than carry on within 15 mm:', len(slow), 'turn left', middle([r['turn'] for r in slow]), 'speed', middle([r['speed'] for r in slow]))
    for limit in (2, 5, 10):
        near = [r for r in slow if r['away_mm'] < limit and r['turn'] < 5]
        print(f'  within {limit} mm and 5 deg: {len(near)}, wait {middle([r["wait_s"] for r in near])}, jaw open >4 deg over shut {sum(r["jaw"] > r["jaw_shut"] + 4 for r in near)}')
    for name, some in (('ordinary', old), ('mine', slow)):
        print(name, 'jaw now minus jaw when closing begins', middle([r['jaw'] - r['jaw_at_close'] for r in some]))
