"""What tells a grasp that lifts from one that squeezes the piece out, before the jaws close? usage: hemmed_grip.py DATA GOOD_FOLDER ... -- FAILED_FOLDER ...     folders with trajectories/

For each recorded try, at its first tick of closing: ``pad`` millimetres of the pads' height with piece between them, ``wide`` width there, ``slope`` steepest side in degrees, ``lever`` the piece's middle along the pads and ``below`` under the grasp site,
``shares`` share of the 10.5 mm pad that is used. Then how well each number alone parts the two (0.5 nothing, 1 or 0 fully).
"""
import json
from pathlib import Path
import sys

import numpy as np

import place_error
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory


def grip(data, folder):
    recording, arm = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot'), place_error.ARM
    begin, target = recording.doc['correction']['decision_tick'], recording.command['target_index']
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    hand = arm.site(recording['tick_joint_positions_rad'][close].astype(float))
    pose = np.asarray(recording['body_poses_xyz_wxyz'][min(int(np.searchsorted(recording.observation_ticks, close)), len(recording['body_poses_xyz_wxyz']) - 1)][target], float)
    local = (planner.surface_points(recording.pile.part_bytes[target]) @ planner.rotation(pose[3:]).T + pose[:3] - hand[:3]) @ planner.rotation(hand[3:])
    middle = planner.box_centre(local)
    between = local[(np.abs(local[:, 1]) <= .006) & (local[:, 2] > -planner.PAD_BELOW - .0005) & (local[:, 2] < planner.PAD_ABOVE + .0005)]
    pad = float(np.ptp(between[:, 2])) if len(between) else 0.
    wide = float(np.ptp(between[:, 0])) if len(between) else 0.
    slopes = []
    if pad > .002:
        levels = [(z, level.min(), level.max()) for z in np.arange(between[:, 2].min(), between[:, 2].max(), .001) if len(level := between[np.abs(between[:, 2] - z) <= .0011][:, 0]) >= 2]
        if len(levels) > 2:
            z, left, right = np.array(levels).T
            slopes = [abs(np.degrees(np.arctan(np.polyfit(z, edge, 1)[0]))) for edge in (left, right)]
    return dict(pad=pad * 1e3, wide=wide * 1e3, slope=max(slopes, default=np.nan), lever=abs(middle[1]) * 1e3, below=-middle[2] * 1e3, size=float(np.prod(np.maximum(np.ptp(local, axis=0), .003))) * 1e6, pose=recording.doc['pile_id'])


def main():
    data, split = Path(sys.argv[1]), sys.argv.index('--')
    place_error.begin(data)
    sets = [[grip(data, path.parent) for folder in folders for path in sorted(Path(folder).glob('trajectories/*/*/trajectory.json'))] for folders in (sys.argv[2:split], sys.argv[split + 1:])]
    print('lifted', len(sets[0]), 'on', len({r['pose'] for r in sets[0]}), 'piles; not lifted', len(sets[1]), 'on', len({r['pose'] for r in sets[1]}))
    for name in ('pad', 'wide', 'slope', 'lever', 'below', 'size'):
        a, b = (np.array([row[name] for row in rows], float) for rows in sets)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        parts = float(np.mean((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])))
        print(f'{name:6} lifted 10/50/90%', np.percentile(a, [10, 50, 90]).round(1), 'not lifted', np.percentile(b, [10, 50, 90]).round(1), 'parts them', round(parts, 2))
    Path('/tmp/planner/grip.json').write_text(json.dumps(sets, default=float))


if __name__ == '__main__':
    main()
