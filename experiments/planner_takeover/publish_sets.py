"""Copies finished sets to the shared folder. usage: publish_sets.py WORK SHARED [--check-only]

WORK holds rounds of correct_attempts.py (r1, r2, ...) and of other_targets.py (ot*, oteval). A set grows: recordings already
there stay, new ones are added, and none is ever changed. COUNTS.json says what is in each.
"""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

from correct_attempts import select
from other_targets import collect

work, shared = map(Path, sys.argv[1:3])
ROUND_1 = {'grasp-attempts-round2': 'grasp-attempts-20261225', 'grasp-same-state-round2': 'grasp-same-state-20261225'}  # Frozen: SFT round one links these files.


def group(folder):
    return (json.loads((folder / 'trajectory.json').read_text())['correction'].get('same_state') or {}).get('id')


# The evaluation set of round two is complete in itself: it repeats the states of round one, with the targets found since.
SETS = {'grasp-attempts-round2': [('r1', 'attempts'), ('r2', 'attempts'), ('r3', 'attempts'), ('r4', 'attempts')], 'grasp-same-state-round2': [('ot1', 'groups'), ('ot2', 'groups'), ('ot3', 'groups'), ('ot4', 'groups'), ('otrec', 'groups')],
        'EVALUATION-ONLY-grasp-same-state-round2': [('oteval', 'groups'), ('oteval2', 'groups'), ('oteval3', 'groups')]}
for name, parts in SETS.items():
    counts, target = {}, shared / name
    before = list((shared / ROUND_1[name] / 'trajectories').glob('*/traj_*')) if name in ROUND_1 else []
    old, old_groups = {(path.parent.name, path.name) for path in before}, {group(path) for path in before} - {None}
    for part, kind in parts:
        out = work / part
        if not out.exists():
            continue
        if kind == 'attempts':
            report = select(out, sorted(path.stem for path in (out / 'decisions').glob('*.json')))
            del report['rows']
        else:
            report = collect(out)
        counts[part] = report
        for source in sorted((out / 'set' / 'trajectories').glob('*/*')):
            place = target / 'trajectories' / source.parent.name / source.name
            if not place.exists() and (source.parent.name, source.name) not in old and group(source) not in old_groups:
                stage = place.with_name('.new-' + place.name)
                shutil.rmtree(stage, ignore_errors=True)
                shutil.copytree(source, stage)
                stage.rename(place)
    entries = [json.loads(path.read_text()) for path in (target / 'trajectories').glob('*/traj_*/trajectory.json')]
    total = dict(recordings=len(entries), piles=len({doc['pile_id'] for doc in entries}), states=len({(doc['correction'].get('same_state') or {}).get('id') or (doc['correction']['attempt'], doc['correction']['decision']) for doc in entries}),
                 moments=Counter(doc['correction']['moment'] for doc in entries), kinds=Counter(doc['correction']['kind'] for doc in entries))
    (target / 'COUNTS.json').write_text(json.dumps(dict(total=total, parts=counts), indent=1, default=str))
    print(name, json.dumps(total))
