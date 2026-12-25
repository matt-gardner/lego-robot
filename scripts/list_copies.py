"""Motions that are in more than one published set, and which copy to leave out so that each counts once. usage: list_copies.py SHARED OUT.json NAME ...

Earlier names win, so list sets of groups first: a group needs its original piece, a single correction does not need a copy of it.
A group is only left out as a whole; if one of its pieces is elsewhere too, it stays.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

shared, out = Path(sys.argv[1]), Path(sys.argv[2])
first, leave, groups = {}, defaultdict(list), defaultdict(lambda: [0, 0])
for name in sys.argv[3:]:
    for path in sorted((shared / name / 'trajectories').glob('*/traj_*/trajectory.json')):
        doc = json.loads(path.read_text())
        same = (doc['correction'].get('same_state') or {}).get('id')
        twice = doc['motion_sha256'] in first
        if twice:
            leave[name].append(dict(id=doc['trajectory_id'], pile=doc['pile_id'], stays_in=first[doc['motion_sha256']], group=same))
        else:
            first[doc['motion_sha256']] = name
        if same:
            groups[name, same][twice] += 1
split = {key for key, (stay, go) in groups.items() if go and stay}
for name in leave:
    leave[name] = [row for row in leave[name] if (name, row['group']) not in split]
out.write_text(json.dumps(dict(leave_out=leave, order=sys.argv[3:]), indent=1))
print(len(first), 'different motions; copies to leave out', {name: len(rows) for name, rows in leave.items()}, '; groups kept whole although a piece of them is elsewhere too', Counter(name for name, _ in split))
