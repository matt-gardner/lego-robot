"""List of a lesson set whose answers use the looser steps or let go of a wrong piece first (play_answers.py, wrong_piece.py). usage: lesson_list.py NAME [--no-limit]

other-commands/NAME/before-lift -> results/NAME: rows.jsonl of the audit must be there. Out go: hand through itself, joints behind, reserved piles, and
off its own plan   where the jaws close over 4 mm or 10 degrees from the grasp the answer chose (the audit's "out of place" asks for the nearest grasp by the usual limits, which such pieces do not have)
moves the others   largest shift over 20 mm or more than 8 pieces over 5 mm, W aside (the audit's 3 mm hold for grasps by the usual limits)
turns back         the wrist rolls over 60 degrees more than the way to its grasp asks for
The audit's rules on long ways, early descent and larger turns speak about hands that stand free; an answer that has to go up and out breaks them by its nature. For kinds that do not go out they are kept.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import new_starts  # First: sets thread counts before numpy.
import numpy as np

from arrival import arrived
from so101 import grasp_continuation as grasping

E = Path('/mnt/data/lego-planner-takeover')
HARD = 'through itself', 'behind', 'reserved'
SOFT = 'early', 'long way round', 'larger turn'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('name')
args = parser.parse_args()
results, arm = E / 'results' / args.name, new_starts.begin(E / 'data')
assert not (results / 'CLOSED').exists()
use, out, kinds, sizes = [], {}, Counter(), Counter()
for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()):
    folder = Path(row['folder'])
    doc = json.loads((folder / 'trajectory.json').read_text())
    entry = doc['correction']
    kind = entry['side']['place'] + (' (out)' if entry['side'].get('way') == 'out' or 'wrong piece' in entry.get('play_moment', '') else '')
    named = [rule for rule in row['named'] if rule in HARD] if 'error' not in row else ['not measured']
    if not kind.endswith('(out)') and entry.get('source_state') != 'play':
        named += [rule for rule in row.get('named', ()) if rule in SOFT]
    with np.load(folder / 'motion.npz') as file:
        phases, joints, told = file['tick_phase'], file['tick_joint_positions_rad'].astype(float), file['requested_joint_targets_rad'].astype(float)
    begin, last = entry['decision_tick'], entry['tries'][-1]
    close = begin + int(np.flatnonzero(arrived(phases, told)[begin:] == 'close')[0])
    if last.get('grasp'):
        hand, plan = arm.site(joints[close]), np.asarray(last['grasp'], float)
        reach = arm.site(np.asarray(last['grasp_joints'], float))  # A little higher than the grasp itself where the fingers must clear the table.
        if min(np.linalg.norm(hand[:3] - plan[:3]), np.linalg.norm(hand[:3] - reach[:3])) > .004 or np.degrees(grasping.turn_between(hand[3:], plan[3:])) > 10:
            named.append('off its own plan')
        rolled = float(np.abs(np.diff(told[begin:close:10, 4])).sum())
        if np.degrees(rolled - abs(last['grasp_joints'][4] - joints[begin, 4])) > 60:
            named.append('turns back')
    shift = (entry.get('hemmed') or {}).get('shift_mm') or {}
    if shift.get('largest', [0])[0] > 20 or shift.get('moved', 0) > 8:
        named.append('moves the others')
    if named:
        out[doc['recording_id']] = named
    else:
        use.append((doc['recording_id'], doc['recording_sha256'], folder))
        kinds[kind] += 1
        sizes['80+' if len(np.load(folder / 'motion.npz')['body_poses_xyz_wxyz'][0]) >= 80 else '40-79'] += 1
use.sort()
(results / 'use.txt').write_text(''.join(f'{key}\n' for key, *_ in use))
digest = hashlib.sha256(''.join(f'{key} {sha}\n' for key, sha, _ in use).encode()).hexdigest()
(results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
(results / 'drop.txt').write_text(''.join(f"{key} {', '.join(named)}\n" for key, named in out.items()))
print(len(use), 'of', len(use) + len(out), 'usable;', dict(kinds), dict(sizes), len({key.split('-')[0] for key, *_ in use}), 'piles; out', Counter(rule for named in out.values() for rule in named).most_common(), digest[:12])
Path('/tmp/planner/lesson-folders.txt').write_text(' '.join(str(folder) for *_, folder in use))
