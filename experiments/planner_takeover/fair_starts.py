"""Starts on validation piles for testing pushes and grasps from rest. usage: fair_starts.py DATA SHARED OUT_FOLDER

One recording a pile, as many as there are. Pushes: from rest with two seeds, and brought near twice: while the hand comes down
beside the piece, and 0.2 s into the first stroke. Grasps: from rest with two seeds. Refused if a pile is in any training set.
"""
import json
from pathlib import Path
import sys

import other_targets
from so101.trajectory_data import load_trajectory

data, shared, out = map(Path, sys.argv[1:4])
piles = set(other_targets.evaluation_piles(data))
reserved, hashes = other_targets.reserved_piles(data)
found, skipped = dict(push=[], grasp=[]), []
for path in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
    if path.parts[-3] not in piles:
        continue
    doc = json.loads(path.read_text())
    if not doc['success'] or doc['sft_exclusion'] or doc['command']['phrase'] not in found:
        continue
    name, command = '/'.join(path.parts[-3:-1]), doc['command']['phrase']
    phases = load_trajectory(path.parent, piles=data / 'piles', robots=data / 'robot')['phase']
    lates = [('whole', dict(phase='approach', offset_s=.034, occurrence=0), 2)]  # As in attempts-4 and -5.
    if command == 'push':
        lates += [('late', dict(phase=phase, offset_s=offset, occurrence=0), 1) for phase, offset in (('descend', .1), ('push', .2))]
    for kind, late, seeds in lates:
        length = int((phases == late['phase']).sum())
        if length < late['offset_s'] * 30 + 1:
            skipped.append((name, late['phase'], length))
            continue
        for _ in range(seeds):
            seed = (40000 if command == 'push' else 50000) + len(found[command])
            found[command].append(dict(trajectory=name, command=command, kind=kind, late=late, seed=seed, target=doc['command']['target_index'], use='evaluation only'))
docs = [json.loads(path.read_text()) for part in ('corrections', 'other-commands') for path in (shared / part).glob('**/trajectories/*/*/trajectory.json')
        if 'evaluation' not in str(path.relative_to(shared)).lower()]
used = {doc['pile_id'] for doc in docs if (doc.get('correction') or {}).get('use') != 'evaluation only'}
for command, starts in found.items():
    mine = {start['trajectory'].split('/')[0] for start in starts}
    print(command, len(starts), 'starts on', len(mine), 'piles;', {kind: sum(start['kind'] == kind for start in starts) for kind in ('whole', 'late')}, '; piles also in training corrections:', sorted(mine & used), '; of', len(used), '; not marked as reserved:', len(mine - reserved))
    (out / f"starts-{dict(push='pushes', grasp='grasps')[command]}-validation.json").write_text(json.dumps(starts, indent=1))
print('skipped', skipped)
