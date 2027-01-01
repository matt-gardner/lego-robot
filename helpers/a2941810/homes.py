"""Where the last way home of every push begins, for draws.py (HOMEWARD): homes.json {trajectory: first observation of the last retract with the hand more than 5 cm from the piece}. Only recordings whose piece then lies within 8 mm of the goal; what lifts off with more to go is no way home. usage: homes.py round-rlN      CPU; what is known is not read again."""
import json
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent


def read():
    return json.loads((W / 'homes.json').read_text()) if (W / 'homes.json').exists() else {}


def home_of(trajectory):
    phases = [str(phase) for phase in np.asarray(trajectory['phase'])]
    first = len(phases)
    while first and phases[first - 1] in ('retract', 'rest'):
        first -= 1
    if first == len(phases) or first == 0:
        return None
    piece = np.asarray(trajectory['body_poses_xyz_wxyz'][first])[trajectory.command['target_index'], :2]
    return first if np.linalg.norm(piece - np.asarray(trajectory.command['goal_xy'], float)) <= .008 else None


def far_on_the_way(trajectory, metres=.05):
    """The first observation of that way home with the hand more than 5 cm from the piece. What comes before is where the choice falls between leaving and another stroke, and is not thinned out (coordinator, Dec 30)."""
    from push_panel import hand

    first = home_of(trajectory)
    if first is None:
        return None
    joints, piece = np.asarray(trajectory['joint_positions_rad']), np.asarray(trajectory['body_poses_xyz_wxyz'])[:, trajectory.command['target_index'], :3]
    return next((f for f in range(first, len(joints)) if np.linalg.norm(hand(joints[f]) - piece[f]) > metres), None)


if __name__ == '__main__':
    sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory

    C = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
    report, known = SftView(C / 'sft/revisions' / current(C / 'sft')).report, read()
    names = sorted({row['trajectory'] for row in report['recordings'].values() if row['command'] == 'push'})
    for name in names:
        if name not in known:
            known[name] = far_on_the_way(load_trajectory(C / 'trajectories' / name))
    part = W / 'homes.part'
    part.write_text(json.dumps(known))
    part.replace(W / 'homes.json')
    print('HOMES', sys.argv[1], len(names), 'pushes,', sum(known[name] is not None for name in names), 'with a way home that begins at the goal')
