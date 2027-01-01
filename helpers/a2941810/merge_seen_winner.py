"""The no-roll lists as the winner had them: every old recording keeps its line of blind-of-g; a new grasp teaches no roll before `seen` only if it turns TURN degrees or more before that
(the winner's lists: 92% of the recordings above 30 degrees, 54-73% from 15 to 30, 0-5% below 10). usage: merge_seen_winner.py SET SEEN.json ...      Writes W/blind-SET/."""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA, TURN = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', 15.
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.blind_grasps import first_good_frames
from so101.trajectory_data import load_trajectory

store = DATA / 'corrections' / sys.argv[1] / 'sft'
rows = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())['recordings']
known, new = json.loads((W / 'blind-of-g/corrections.json').read_text()), {}
for file in sys.argv[2:]:
    data = json.loads(Path(file).read_text())
    new.update(data.get('recordings', data))
grasps = {rid for rid, row in rows.items() if row['command'] == 'grasp'}
missing = grasps - set(known) - set(new)
assert not missing, f'{len(missing)} new grasps without a frame of seeing, such as {sorted(missing)[:3]}'
table = {rid: known[rid] for rid in known if rid in grasps}
for rid in sorted(grasps - set(known)):
    row = dict(new[rid])
    assert row['seen'] is None or type(row['seen']) is int, rid
    roll = np.degrees(np.asarray(load_trajectory(store.parent / 'trajectories' / rows[rid]['trajectory'])['joint_positions_rad'])[:, 4])
    row['done150'] = None if row['seen'] is None else float(roll[min(row['seen'], len(roll) - 1)] - roll[row['start']])
    row['blind'] = row['done150'] is not None and abs(row['done150']) >= TURN
    table[rid] = row
out = W / f'blind-{sys.argv[1]}'
out.mkdir()
(out / 'corrections.json').write_text(json.dumps(table))
for name in ('ordinary', 'heldout'):
    (out / f'{name}.json').write_bytes((W / f'blind-of-g/{name}.json').read_bytes())
fresh = [table[rid] for rid in grasps - set(known)]
print(len(grasps), 'grasps,', len(fresh), 'new, of them without early roll', sum(row['blind'] for row in fresh), '| all without early roll', len(first_good_frames([out / 'corrections.json'])), '| ordinary as the winner')
