"""Chooses mirror scenes for training, those already published left out. usage: choose_mirror_train.py WORK SETS OUT NEAR

Scenes with a lie that needs under 10 degrees and one that needs over 10. OUT/near: from turn-near, so many that NEAR are published in all, always the pile that has the fewest so far,
moving and standing in turn. OUT/far: every one of turn-far, turn-wide-2 and turn-wide up to 100 mm.
"""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

work, sets, out, wanted = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
published = Counter()
for path in sets.glob('grasp-turned-*/trajectories/*/*/trajectory.json'):
    turned = json.loads(path.read_text())['correction'].get('turned')
    if turned:
        published[path.parents[3].name, turned['id'], path.parents[1].name] += 1
known, near_piles = {scene for _, scene, _ in published}, Counter(pile for name, _, pile in published if name == 'grasp-turned-near-20261226')


def scenes(run):
    for path in sorted((work / run / 'states').glob('*.json')):
        job = json.loads(path.read_text())
        works = [row for row in job['rows'] if row['result'] == 'works']
        turns = [abs(row['turns_deg']) for row in works]
        if len(works) > 1 and min(turns) < 10 < max(turns) and job['from_piece_mm'] <= 100 and job['name'] not in known:
            yield job['recording'].split('/')[0], job, works


near = list(scenes('turn-near'))
near, chosen, kinds = [near[k] for k in np.random.default_rng(1).permutation(len(near))], [], Counter()
while near and sum(near_piles.values()) < wanted:
    best = min(range(len(near)), key=lambda k: (near_piles[near[k][0]], kinds[near[k][1]['kind']]))
    pile, job, works = near.pop(best)
    chosen.append((pile, job, works))
    near_piles[pile] += 1
    kinds[job['kind']] += 1
shutil.rmtree(out, ignore_errors=True)
for name, some in (('near', chosen), ('far', [scene for run in ('turn-far', 'turn-wide-2', 'turn-wide') for scene in scenes(run)])):
    for pile, job, works in some:
        for row in works:
            folder = work / row['saved']
            place = out / name / 'trajectories' / folder.parent.name
            place.mkdir(parents=True, exist_ok=True)
            os.symlink(folder, place / folder.name)
    print(name, len(some), 'scenes,', sum(len(works) for *_, works in some), 'recordings,', len({pile for pile, *_ in some}), 'piles;', dict(Counter(job['kind'] for _, job, _ in some)), '; near-square', sum(works[0]['square'] for *_, works in some))
print('near scenes published in all', sum(near_piles.values()), 'on', len(near_piles), 'piles, at most', max(near_piles.values()))
