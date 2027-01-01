"""What do the answers do in the 15 rows that are carried out: close the jaws, move the hand, go down? For rows of turn_render.py / lie_probe.py. CPU, one file at a time.
As a module: Quick() gives for joint rows in radians [n, 50, 6] and the last order [n, 6]: first closing row (99: never), way and drop of the hand in mm over rows 0-14. usage: quick.py ROWS.pkl..."""
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
BELOW, DONE = -.1, 15  # The jaw angle of closing_check.py; the rows carried out before the next plan.


class Quick:
    def __init__(self):
        from so101.off_path import robot_geometry
        files = sorted((Path(os.environ['LEGO_ROOT']) / 'data/robot').glob('robot-*.json'))
        self.robot = robot_geometry(str(files[0]))
        q = np.array([.1, -.4, .5, .6, .2, .3])
        assert all(np.allclose(robot_geometry(str(f)).hand(q), self.robot.hand(q), atol=1e-4) for f in files), 'robots of different shape'

    def __call__(self, plans, last):
        plans, last = np.asarray(plans, float), np.asarray(last, float)
        shut = plans[:, :, 5] < last[:, None, 5] - .1  # Begins to close: .1 rad below the last order. The planner takes about 18 rows from there to shut.
        first = np.where(shut.any(1), shut.argmax(1), 99)
        first[last[:, 5] < BELOW] = -1  # Closed already before the plan: says nothing.
        begin, end = (np.array([self.robot.hand(q) for q in some]) * 1000 for some in (last, plans[:, DONE - 1]))
        return first, np.linalg.norm(end - begin, axis=1), begin[:, 2] - end[:, 2], np.degrees(np.abs(plans[:, DONE - 1, 4] - last[:, 4]))


def radians(joints):
    """The model's joint units (arm in degrees, jaws in % of their range) as radians."""
    joints = np.asarray(joints, float)
    return np.concatenate((np.radians(joints[..., :5]), (joints[..., 5:] - 9.09) / 52.09), -1)


def kind(first, way, drop, turn):
    """quick: begins to close within the carried-out rows, or goes down 6 mm or more in them; waits: next to nothing happens there, no closing, under 4 mm of way and under 3 degrees of turn, so the next picture is the same again."""
    return np.where(first == -1, 'closed', np.where((first < DONE) | (drop >= 6), 'quick', np.where((first >= DONE) & (way < 4) & (turn < 3), 'waits', 'other')))


def main():
    measure = Quick()
    for file in sys.argv[1:]:
        rows = [r for r in pickle.loads(Path(file).read_bytes()) if r.get('wanted') is not None]
        first, way, drop, turn = measure([r['wanted'] for r in rows], [r['applied'] for r in rows])
        kinds, need = kind(first, way, drop, turn), np.array([abs(r['need']) for r in rows])
        names, counts = np.unique(kinds, return_counts=True)
        print(file, len(rows), {str(n): f'{c / len(rows):.0%}' for n, c in zip(names, counts)}, '| closes in rows 0-14', f'{((first >= 0) & (first < DONE)).mean():.0%}', '| way in 0.5 s, middle', way.mean().round(1), '| of the turns over 8 deg wait', f"{(kinds[need > 8] == 'waits').mean():.0%}", '| of those with up to 8', f"{(kinds[need <= 8] == 'waits').mean():.0%}", flush=True)
        del rows


if __name__ == '__main__':
    main()
