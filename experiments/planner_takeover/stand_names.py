"""Honest names for the answers of stand_pick.py's sets, before the audit. usage: stand_names.py DATA other-commands/NAME/before-lift

They are asked for as "right already", which own_attempts.py answers from the hand's own nearest grasp. Whether the hand was right is measured here as own_attempts.right_already does it: at most 15 mm beside and 15 mm above the nearest
fitting grasp and 5 degrees off. Those keep the name, and with it the audit's rule that they must not turn; all others become "stands free". ``correction.off_right`` has the numbers."""
import json
from pathlib import Path
import sys

import new_starts
import numpy as np
import place_error

from from_rest import Judge
from so101.trajectory_data import load_trajectory

data, root = Path(sys.argv[1]), Path(sys.argv[2])
assert not (data.parent / 'results' / root.parent.name / 'CLOSED').exists()
new_starts.begin(data)
place_error.begin(data)
for path in sorted(root.glob('trajectories/*/*/trajectory.json')):
    doc = json.loads(path.read_text())
    entry = doc['correction']
    if 'off_right' in entry:
        continue
    recording = load_trajectory(path.parent, piles=data / 'piles', robots=data / 'robot')
    tick = entry['decision_tick']
    frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    at = Judge(recording, recording.command['target_index'])(recording['body_poses_xyz_wxyz'][frame].astype(float), recording['tick_joint_positions_rad'][tick].astype(float))
    right = bool(at and at['level'] <= 15 and at['high'] <= 15 and abs(at['turn']) <= 5)
    entry['off_right'] = at and dict(level_mm=round(at['level'], 1), high_mm=round(at['high'], 1), turn_deg=round(at['turn'], 1))
    entry['made'] = 'own grasp, ' + ('right already' if right else 'stands free')
    print(doc['pile_id'], entry['made'], entry['off_right'], flush=True)
    part = path.with_suffix('.part')
    part.write_text(json.dumps(doc))
    part.rename(path)
