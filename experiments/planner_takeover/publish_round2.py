"""Publishes finished sets of round two into new folders. usage: publish_round2.py WORK SHARED NAME ...

Every folder is complete in itself. A remade set holds the new recordings and unchanged copies of the old ones that stayed
right, so it can take the old set's place; ``replacements.json`` says what became of each old recording. Groups of which
fewer than two pieces are left, or not the original one, are left out. Nothing that is already published is changed.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

work, shared = map(Path, sys.argv[1:3])
OLD = {'grasp-attempts-remade-20261225': ('grasp-attempts-20261225', 'remake-attempts'),
       'grasp-same-state-remade-20261225': ('grasp-same-state-20261225', 'remake-groups'),
       'EVALUATION-ONLY-grasp-same-state-remade-20261225': ('EVALUATION-ONLY-grasp-same-state-20261225', 'remake-evaluation'),
       'grasp-same-state-new-piles-20261225': (work / 'otrec-shape/set', 'otrec-shape-fast')}
NEW = {'grasp-close-now-20261225': 'close-now', 'EVALUATION-ONLY-grasp-close-now-20261225': 'close-now-eval'}
for first in list(OLD):  # The same sets with their standing low hands done once more.
    OLD[first.replace('-20261225', '-final-20261225')] = first, 'quick-' + first

AGAIN = {f'grasp-{name}-final2-20261225': (f'grasp-{name}-final-20261225' if name != 'close-now' else 'grasp-close-now-20261225', f'again/{name}')
         for name in ('attempts-remade', 'same-state-remade', 'close-now')}  # Only the few whose answer began anew or opened the jaws again.
OLD.update({name: (old, part if part.endswith('close-now') else part + '-final') for name, (old, part) in AGAIN.items()})


def through(base, found):
    """What became of the recordings that ``base``'s own list starts from, after ``found`` changed ``base`` itself."""
    path = base / 'replacements.json'
    if not path.exists():
        return found
    whole = {}
    for old, row in json.loads(path.read_text()).items():
        now = found.get(row.get('new', old))
        whole[old] = row if 'none' in row else dict(none='too few pieces of its state were left') if now is None else now if 'kept' not in now else row
    return whole


def folders(root):
    return {path.parent.name: path.parent for path in (root / 'trajectories').glob('*/traj_*/trajectory.json')}


def states(root):
    return [json.loads(path.read_text()) for path in sorted((root / 'states').glob('*.json'))]


for name in sys.argv[3:]:
    found, facts = {}, {}
    if name in OLD:
        old, part = OLD[name]
        before, after = folders(shared / old if isinstance(old, str) else old), folders(work / part)
        for state in states(work / part):
            found.update(state)
        if name in AGAIN:
            found.update({key: dict(kept='its answer goes on as it should') for key in before.keys() - found.keys()})
        missing = before.keys() - found.keys()
        if missing:
            raise SystemExit(f'{name}: {len(missing)} old recordings have no answer yet')
        chosen = [after[row['new']] if 'new' in row else before[key] for key, row in found.items() if key in before and 'none' not in row]
        groups = defaultdict(list)
        for folder in chosen:
            doc = json.loads((folder / 'trajectory.json').read_text())
            groups[(doc['correction'].get('same_state') or {}).get('id') or folder.name].append((folder, doc))
        whole = {key: members for key, members in groups.items() if 'same_state' not in members[0][1]['correction'] or
                 len(members) > 1 and members[0][1]['correction']['same_state']['original_target'] in [doc['command']['target_index'] for _, doc in members]}
        chosen = [folder for members in whole.values() for folder, _ in members]
        facts = dict(old=len(before), new=sum('new' in row for row in found.values()), kept=Counter(row['kept'] for row in found.values() if 'kept' in row), none=Counter(row['none'] for row in found.values() if 'none' in row),
                     groups_left_out=len(groups) - len(whole))
    else:
        saved = {Path(row['saved']).name for state in states(work / NEW[name]) for row in state if 'saved' in row}
        chosen, used = [], Counter()
        rank = lambda item: (json.loads((item[1] / 'trajectory.json').read_text())['correction']['source_state'] != 'attempt', item[0])
        for _, folder in sorted(((key, folder) for key, folder in folders(work / NEW[name]).items() if key in saved), key=rank):  # A policy's own states first, and no pile more than twice.
            used[folder.parent.name] += 1
            if used[folder.parent.name] <= 2:
                chosen.append(folder)
    target = shared / name
    for folder in chosen:
        place = target / 'trajectories' / folder.parent.name / folder.name
        if not place.exists():
            stage = place.with_name('.new-' + place.name)
            shutil.rmtree(stage, ignore_errors=True)
            shutil.copytree(folder, stage)
            stage.rename(place)
    there = folders(target)
    if there.keys() != {folder.name for folder in chosen}:
        raise SystemExit(f'{name}: {len(there)} recordings published, {len(chosen)} chosen')
    docs = [json.loads((folder / 'trajectory.json').read_text()) for folder in there.values()]
    frames = []
    for folder, doc in zip(there.values(), docs):
        with np.load(folder / 'motion.npz') as file:
            at = np.rint(file['time_s'] / .002) - doc['correction']['decision_tick']
        frames.append((int((at <= 0).sum()), int((at > 0).sum())))
    total = dict(recordings=len(docs), piles=len({doc['pile_id'] for doc in docs}), states=len({(doc['correction'].get('same_state') or {}).get('id') or (doc['correction']['attempt'], doc['correction']['decision']) for doc in docs}),
                 moments=Counter(doc['correction']['moment'] for doc in docs), kinds=Counter(doc['correction']['kind'] for doc in docs), made=Counter(doc['correction'].get('made') for doc in docs),
                 evaluation_only=sum(doc['correction'].get('use') == 'evaluation only' for doc in docs), fewest_frames_before_and_after=[min(a for a, _ in frames), min(b for _, b in frames)],
                 most_from_one_pile=max(Counter(doc['pile_id'] for doc in docs).values()))
    if found:
        base = shared / old if isinstance(old, str) else old
        listed = through(base, found)
        gone = {key for key, row in listed.items() if 'none' not in row and row.get('new', key) not in there}
        listed.update({key: dict(none='too few pieces of its state were left') for key in gone})
        if {row.get('new', key) for key, row in listed.items() if 'none' not in row} != there.keys():
            raise SystemExit(f'{name}: replacements.json and the recordings do not agree')
        (target / 'replacements.json').write_text(json.dumps(listed, indent=1))
        facts['since_the_first_set'] = Counter(next(iter(row)) for row in listed.values())
    (target / 'COUNTS.json').write_text(json.dumps(dict(total=total, remade=facts), indent=1))
    print(name, json.dumps(total), json.dumps(facts))
