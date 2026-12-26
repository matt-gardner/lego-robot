"""Takes what the audit rules name out of the chosen crowded scenes. usage: trim_crowded.py CHOSEN BAD.json OUT

A scene stays if, of what is left, "right" and at least one turning lie remain and the loader's own check finds no difference between its lies apart from the turned pieces.
"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import sys

from so101 import corrections
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/data/lego-planner-takeover/data')
chosen, out = Path(sys.argv[1]), Path(sys.argv[3])
named = json.loads(Path(sys.argv[2]).read_text())
bad = {**named['faults'], **{key: ['through the arm itself'] for key in named['itself']}}
shutil.rmtree(out, ignore_errors=True)
for band in ('near', 'far'):
    scenes, why = defaultdict(list), Counter()
    for path in sorted((chosen / band).glob('trajectories/*/*')):
        recording = load_trajectory(path.resolve(), piles=DATA / 'piles', robots=DATA / 'robot')
        scenes[recording.doc['correction']['turned']['id']].append((path.resolve(), recording))
    kept, lies, piles, together = 0, Counter(), Counter(), Counter()
    for name, some in scenes.items():
        good = [(path, recording) for path, recording in some if path.name not in bad]
        why.update(word for path, _ in some for word in bad.get(path.name, ()))
        told = {recording.doc['correction']['turned']['lie'] for _, recording in good}
        if 'right' not in told or len(told) < 2:
            why['scene without both kinds of lie, answers'] += len(good)
            continue
        if any(corrections.turned_difference(good[0][1], other) for _, other in good[1:]):
            why['the loader finds another difference, answers'] += len(good)
            continue
        kept += 1
        piles[good[0][1].doc['pile_id']] += 1
        together[1 + len(good[0][1].doc['correction']['turned'].get('together') or [])] += 1
        for path, recording in good:
            lies[recording.doc['correction']['turned']['lie']] += 1
            link = out / band / 'trajectories' / path.parent.name / path.name
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(path, link)
    print(band, kept, 'scenes', sum(lies.values()), 'answers', dict(lies), len(piles), 'piles, at most', max(piles.values()), 'from one; pieces turned together', dict(sorted(together.items())), '; out', dict(why))
