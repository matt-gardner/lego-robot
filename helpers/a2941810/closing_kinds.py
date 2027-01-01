"""Lists for N4, the sets "is it between the jaws, missed, or held": kinds (one weight each), what to leave out, and when the grasps see their piece.
Only recordings that passed the big set's check (all-corrections-1) are used. Writes W/closing-n4/. Files only.

usage: closing_kinds.py"""
from collections import Counter
import json
import os
from pathlib import Path

W, P, D = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT']) / 'data/corrections'
SETS = ('corrections/grasp-closing-20261226', 'other-commands/round-3-addition-place-pairs')
NAMES = {'closing: open beside': 'beside', 'closing: in place': 'between', 'closing: shut beside': 'missed', 'closing: holds': 'holds',
         'holds': 'holds', 'missed': 'missed', 'dropped': 'missed', 'at the goal': 'goal', 'at the goal, still': 'goal'}
store = D / 'all-corrections-1/sft'
big = json.loads((store / 'revisions' / json.loads((store / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
rid_of = {row['trajectory']: rid for rid, row in big['recordings'].items()}
sees = json.loads((W / 'blind-real/corrections.json').read_text())
kinds, seen, drop, count = {}, {}, [], Counter()
for name in SETS:
    for folder in sorted((P / name / 'trajectories').glob('pile_*/traj_*')):
        doc = json.loads((folder / 'trajectory.json').read_text())
        rid, own = doc['recording_id'], f'{folder.parent.name}/{folder.name}'
        kind = NAMES[doc['correction']['made']]
        if own not in rid_of:
            drop.append(own)
            count[Path(name).name, 'left out', kind] += 1
            continue
        assert rid_of[own] == rid, own
        kinds[rid] = kind
        count[Path(name).name, 'used', kind] += 1
        if doc['command']['phrase'] == 'grasp':
            seen[rid] = {key: sees[rid][key] for key in ('seen', 'closes', 'start')}
out = W / 'closing-n4'
out.mkdir(exist_ok=True)
(out / 'kinds.json').write_text(json.dumps(kinds))
(out / 'frames.json').write_text(json.dumps(seen))
(out / 'leave-out.txt').write_text('\n'.join(drop) + '\n')
for key, number in sorted(count.items()):
    print(*key, number)
print(len(kinds), 'used,', len(seen), 'grasps with a frame of seeing,', len(drop), 'left out')
