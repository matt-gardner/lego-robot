"""Publishes sets that are new, from finished work folders. usage: publish_new.py WORK SHARED NAME PART [PART ...] [--again FOLDER ...] [--most-per-pile N] [--evaluation]

PART is a folder with ``trajectories``: ``all`` of other_targets.py, where only states count in which the original piece worked,
or a finished choice such as ``set``. A state with several pieces keeps ``correction.same_state``; one that is left with a single
recording loses it, since a loader takes it for a group. ``--again`` are folders of remake_corrections.py: what they made anew takes
the old one's place, and what no longer works is left out. Nothing that is already published is changed.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
parser.add_argument('shared', type=Path)
parser.add_argument('name')
parser.add_argument('parts', nargs='+')
parser.add_argument('--again', nargs='*', default=[])
parser.add_argument('--most-per-pile', type=int)
parser.add_argument('--evaluation', action='store_true')
parser.add_argument('--turned', choices=['only', 'without'], help='of turn_data.py: only the scenes with a turned piece (A), or only the turned hands (B)')
args = parser.parse_args()
target = args.shared / args.name
if target.exists():
    raise SystemExit(f'{target} is there already')

again, made = {}, {}
for name in args.again:
    for path in (args.work / name / 'states').glob('*.json'):
        again.update(json.loads(path.read_text()))
    made.update({path.parent.name: path.parent for path in (args.work / name / 'trajectories').glob('*/traj_*/trajectory.json')})
groups, left = defaultdict(list), Counter()
for part in args.parts:
    for path in sorted((args.work / part / 'trajectories').glob('*/traj_*/trajectory.json')):
        folder, row = path.parent, again.get(path.parent.name, {})
        while row.get('new') in again and again[row['new']] != row:  # Made again more than once.
            row = again[row['new']]
        if 'none' in row:
            left['made again, does not work: ' + row['none']] += 1
            continue
        if 'new' in row:
            folder = made[row['new']]
            left['made again'] += 1
        doc = json.loads((folder / 'trajectory.json').read_text())
        same, turned = doc['correction'].get('same_state'), doc['correction'].get('turned')
        if args.turned and doc['command']['phrase'] != 'grasp':
            raise SystemExit(f"{folder}: turn_data.py makes grasps, this one says {doc['command']['phrase']}")
        if args.turned and bool(turned) != (args.turned == 'only'):
            left['with a turned piece' if turned else 'without a turned piece'] += 1
            continue
        groups[(same or turned or dict(id=folder.name))['id']].append((folder, doc))
chosen, per_pile = [], Counter()
for key, members in groups.items():
    if 'turned' in members[0][1]['correction'] and len(members) == 1:
        left['turned scenes with a single answer'] += 1
        continue
    same = members[0][1]['correction'].get('same_state')
    if same and same['original_target'] not in [doc['command']['target_index'] for _, doc in members]:
        left['states whose own piece did not work'] += 1
        continue
    pile = members[0][1]['pile_id']
    if args.most_per_pile and per_pile[pile] == args.most_per_pile:
        left['states beyond the limit for a pile'] += 1
        continue
    per_pile[pile] += 1
    chosen += [(folder, doc, len(members)) for folder, doc in members]
partial = args.shared / f'.new-{args.name}'
shutil.rmtree(partial, ignore_errors=True)
frames, docs, seen = [], [], set()
for folder, doc, size in chosen:
    if folder.name in seen:
        left['the same recording twice'] += 1
        continue
    seen.add(folder.name)
    if (doc['correction'].get('use') == 'evaluation only') != args.evaluation:
        raise SystemExit(f'{folder}: training and evaluation are mixed up')
    place = partial / 'trajectories' / doc['pile_id'] / folder.name
    shutil.copytree(folder, place)
    if size == 1 and doc['correction'].pop('same_state', None):
        (place / 'trajectory.json').write_text(json.dumps(doc, indent=1))
    with np.load(place / 'motion.npz') as file:
        at = np.rint(file['time_s'] / .002) - doc['correction']['decision_tick']
    frames.append((int((at <= 0).sum()), int((at > 0).sum())))
    docs.append(doc)
total = dict(recordings=len(docs), piles=len(per_pile), states=sum(per_pile.values()), groups=len({doc['correction']['same_state']['id'] for doc in docs if 'same_state' in doc['correction']}),
             turned_scenes=len({doc['correction']['turned']['id'] for doc in docs if 'turned' in doc['correction']}),
             moments=Counter(doc['correction']['moment'] for doc in docs), kinds=Counter(doc['correction']['kind'] for doc in docs), made=Counter(str(doc['correction'].get('made')) for doc in docs),
             fewest_frames_before_and_after=[min(a for a, _ in frames), min(b for _, b in frames)], most_states_from_one_pile=max(per_pile.values()))
(partial / 'COUNTS.json').write_text(json.dumps(dict(total=total, parts=args.parts, left_out=left), indent=1))
partial.rename(target)
print(args.name, json.dumps(total), json.dumps(left))
