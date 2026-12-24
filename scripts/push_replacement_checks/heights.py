"""Heights around each stroke of a push: asked and reached hand height, and the target's lowest and highest point. Arguments: recordings."""
import json, sys
import open_lifts as o
import numpy as np
from so101 import arm_planner as p
arm = o.c.load_arm(str(o.D / 'robot' / o.c.ROBOT))
for name in sys.argv[1:]:
    folder = o.D / 'trajectories' / name
    t = o.load_trajectory(folder)
    target = json.loads((folder / 'trajectory.json').read_bytes())['command']['target_index']
    phase = t['tick_phase']
    change = np.r_[np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]]), len(phase)]
    raw = p.surface_points(t.pile.part_bytes[target])
    print(name)
    for a, b in zip(change[:-1], change[1:]):
        if str(phase[a]) != 'push':
            continue
        out = []
        for tick in (a, b - 1):
            f = max(0, int(np.searchsorted(t.observation_ticks, tick)) - 1)
            pose = t['body_poses_xyz_wxyz'][f][target]
            z = (raw @ p.rotation(pose[3:]).T + pose[:3])[:, 2]
            asked, reached = (arm.site(np.asarray(t[k][tick], float))[2] for k in ('requested_joint_targets_rad', 'tick_joint_positions_rad'))
            out.append(f'asked {asked * 1e3:.0f} reached {reached * 1e3:.0f} piece {z.min() * 1e3:.0f}..{z.max() * 1e3:.0f}')
        print('  stroke start:', out[0], '| end:', out[1], flush=True)
