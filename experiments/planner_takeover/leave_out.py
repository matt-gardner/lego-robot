"""One list of what a training leaves out: copies and answers that first turn the wrong way. usage: leave_out.py SETS WRONG.json OUT.json NAME ...

Every entry is final: leave it out, whatever else is on the list. Of recordings with the same motion one stays, the first by the order of the names, so list sets of groups first.
A wrong answer goes with its group, and wherever else its motion is. A right one whose group goes stays where it also stands alone. Groups stay whole or go whole.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sets, wrong = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
rows, names = [], sys.argv[4:]
for name in names:
    for path in sorted((sets / name / 'trajectories').glob('*/traj_*/trajectory.json')):
        doc = json.loads(path.read_text())
        rows.append(dict(set=name, id=doc['trajectory_id'], pile=doc['pile_id'], motion=doc['motion_sha256'], group=(doc['correction'].get('same_state') or doc['correction'].get('turned') or {}).get('id')))
itself = {(name, rid) for name, ids in wrong['wrong_themselves'].items() for rid in ids}
bad = {row['motion'] for row in rows if (row['set'], row['id']) in itself}
bad_groups = {(row['set'], row['group']) for row in rows if row['group'] and row['motion'] in bad}
groups = defaultdict(list)
for row in rows:
    if row['motion'] in bad:
        row['why'] = 'turns the wrong way first'
    elif row['group'] and (row['set'], row['group']) in bad_groups:
        row['why'] = 'another answer of its group turns the wrong way first'
    else:
        groups[row['set'], row['group'] or row['id']].append(row)
stays, split = {}, 0
for own in groups.values():  # In the order of the names.
    known = [row['motion'] in stays for row in own]
    if all(known):
        for row in own:
            row.update(why='copy', copy_of=stays[row['motion']])
    else:
        split += any(known)
        for row in own:
            stays.setdefault(row['motion'], f"{row['set']}/{row['id']}")
leave = {name: [{key: row[key] for key in ('id', 'pile', 'group', 'why', 'copy_of') if row.get(key)} for row in rows if row['set'] == name and 'why' in row] for name in names}
kept = Counter(row['set'] for row in rows if 'why' not in row)
Path(sys.argv[3]).write_text(json.dumps(dict(how='Leave out every entry.', leave_out={name: own for name, own in leave.items() if own}, order=names, recordings=Counter(row['set'] for row in rows), kept=kept), indent=1))
again = Counter(row['motion'] for row in rows if 'why' not in row)
print(f"{'set':58} recordings  leave out  stay")
for name in names:
    print(f"{name:58} {kept[name] + len(leave[name]):10} {len(leave[name]):10} {kept[name]:5}")
print('together', len(rows), 'recordings;', sum(kept.values()), 'stay;', dict(Counter(row['why'] for row in rows if 'why' in row)), f'; {split} groups stay whole although {sum(n - 1 for n in again.values())} of their motions stand elsewhere too')
