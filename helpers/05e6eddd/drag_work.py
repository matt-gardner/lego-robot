"""drag_work.py WORK [--do]   Before publishing other-commands/WORK: its place answers in which the piece tips over 15 degrees or slides over 5 mm after the hand has let go, or another piece is set down with the told one (rules of loop_one.py). --do puts them into audit/left-out.txt."""
import json
import sys
from pathlib import Path

import numpy as np

work, bad, looked = Path('/mnt/data/lego-planner-takeover/other-commands') / sys.argv[1], [], 0
left = set((work / 'audit/left-out.txt').read_text().split())
for folder in sorted((work / 'trajectories').glob('*/traj_*')):
    doc = json.loads((folder / 'trajectory.json').read_text())
    if doc['command']['phrase'] != 'place' or folder.name in left:
        continue
    i, looked = doc['command']['target_index'], looked + 1
    with np.load(folder / 'motion.npz') as m:
        phases, times, poses = m['tick_phase'].astype(str), m['time_s'], m['body_poses_xyz_wxyz'].astype(float)
    tick = doc['correction']['decision_tick']
    start = int(np.searchsorted(times, tick * .002 - 1e-6))
    k = min(int(np.searchsorted(times, (tick + list(phases[tick:]).index('retract')) * .002)), len(poses) - 1)
    turn = np.degrees(2 * np.arccos(min(1., abs(float(poses[k, i, 3:] @ poses[-1, i, 3:])))))
    shift = np.linalg.norm(poses[-1, i, :3] - poses[k, i, :3])
    ways = poses[start:, :, :3]
    ways = ways[int(ways[:, i, 2].argmax()):]
    ways = ways - ways[0]
    down = -ways[-1][:, 2]
    along = (np.linalg.norm(ways - ways[:, [i]], axis=2).max(0) < .03) & (down > .015)
    along[i] = False
    far = np.linalg.norm(poses[-1, :, :3] - poses[start, :, :3], axis=1)
    far[i] = 0
    if far.max() > .080:
        bad.append((folder.name, f'{folder.parent.name} another piece ends {far.max() * 1e3:.0f} mm from where it lay'))
    elif shift > .005 or turn > 15 and shift > .001:
        bad.append((folder.name, f'{folder.parent.name} tips {turn:.0f} deg, slides {shift * 1e3:.1f} mm after release'))
    elif down[i] > .015 and along.any():
        bad.append((folder.name, f'{folder.parent.name} sets another piece down too'))
print(looked, 'places,', len(bad), 'bad', *bad, sep='\n')
if '--do' in sys.argv:
    with (work / 'audit/left-out.txt').open('a') as file:
        file.writelines(name + '\n' for name, _ in bad)
