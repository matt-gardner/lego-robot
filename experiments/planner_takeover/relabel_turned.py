"""Corrects the command of recordings that turn_data.py saved before it named them grasps itself. usage: relabel_turned.py OUT/all

Those that began as a place recording kept its command and goal, although planner, motion and success check were a grasp's.
Neither the motion nor any identity depends on the command, so only the entry ``command`` changes.
"""
from collections import Counter
import json
from pathlib import Path
import sys

done = Counter()
for path in sorted(Path(sys.argv[1]).glob('trajectories/*/traj_*/trajectory.json')):
    doc = json.loads(path.read_text())
    before = doc['command']
    if before['phrase'] == 'grasp':
        done['was a grasp'] += 1
        continue
    if before['phrase'] != 'place' or not doc['correction']['tries'][-1]['success'] or 'grip_share' not in doc['outcome']:
        raise SystemExit(f'{path}: not a grasp')
    doc['command'] = dict(phrase='grasp', target_index=before['target_index'], goal_xy=None)
    path.write_text(json.dumps(doc, indent=1))
    done['place, now grasp'] += 1
print(dict(done))
