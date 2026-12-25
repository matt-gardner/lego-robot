"""How far a hand near its piece gets in the first half second after the decision. usage: first_half_second.py DATA TRAJECTORIES ...

Only ways to a grasp that are not already in the shape of recordings, from within 40 mm. "Way" is the real hand's, up to
where it stands when closing begins. Standing: under 10 mm/s at the decision.
"""
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion

HALF = 250


def facts(folder, arm):
    doc = json.loads((folder / 'trajectory.json').read_text())
    correction = doc['correction']
    if correction['kind'] in ('as recorded', 'back up'):
        return None
    with np.load(folder / 'motion.npz') as file:
        q, phase = file['tick_joint_positions_rad'], file['tick_phase']
    tick = correction['decision_tick']
    close = np.flatnonzero(phase == 'close')
    close = int(close[close >= tick][0])
    here, half, end, before = (arm.site(q[t]) for t in (tick, min(tick + HALF, close), close, max(0, tick - 25)))
    turn = lambda a, b: np.degrees(2 * np.arccos(min(1., abs(a[3:] @ b[3:]))))
    away, left = np.linalg.norm(here[:3] - end[:3]) * 1e3, np.linalg.norm(half[:3] - end[:3]) * 1e3
    return dict(away=away, left=left, moved=np.linalg.norm(half[:3] - here[:3]) * 1e3, turn=turn(here, end), turn_left=turn(half, end), wait=(close - tick) * .002, still=np.linalg.norm(here[:3] - before[:3]) / .05 < .01, kind=correction['kind'])


def table(rows, title):
    print(f'\n{title}: {len(rows)} low ways')
    print('distance    hand      n   way covered in 0.5 s   turn covered (over 5 deg)   mm moved   closing begins s (25/50/75%)   by 0.7 s')
    for low, high in ((0, 5), (5, 10), (10, 20), (20, 40)):
        for still in (True, False):
            some = [r for r in rows if low <= r['away'] < high and r['still'] == still]
            if len(some) < 3:
                continue
            turned = [1 - r['turn_left'] / r['turn'] for r in some if r['turn'] > 5]
            print(f'{low:2d}-{high:2d} mm  {"standing" if still else "moving":9s}{len(some):4d}   {np.median([1 - r["left"] / max(r["away"], 1e-9) for r in some]):18.0%}   {np.median(turned) if turned else float("nan"):22.0%} ({len(turned)})'
                  f'   {np.median([r["moved"] for r in some]):8.1f}   {" / ".join(f"{v:.2f}" for v in np.percentile([r["wait"] for r in some], [25, 50, 75])):>22s}   {np.mean([r["wait"] <= .7 for r in some]):12.0%}')


if __name__ == '__main__':
    data = Path(sys.argv[1])
    compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
    for root in sys.argv[2:]:
        rows = [row for folder in sorted(Path(root).glob('*/traj_*')) if (row := facts(folder, compare_motion.ROBOT))]
        table([r for r in rows if r['kind'] != 'carry on'], root)
