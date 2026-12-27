"""The hand-over of the look-first versions of corrections from home. usage: look_first_handover_corrections.py OUT RESULTS_DIR CORRECTIONS_DIR ORDINARY_RESULTS_DIR FRAMES.json

After look_first_audit.py, and after look_first_handover.py for the ordinary grasps. CORRECTIONS_DIR: list.txt, wanted.json, skipped.json of look_first_corrections_list.py; FRAMES: frames-<revision>.json of the corrections. Writes into RESULTS_DIR
use.json      {recording_id: {trajectory, old_id, old, seen, start, closes, ...}} of the new recordings that no rule names; old_id is the correction that it replaces
use.txt, drop-ids.txt, replaced.txt, sha256.txt         as for the ordinary grasps
same-as-ordinary.json    {correction id: {ordinary, look_first}} for corrections with the same start and piece as an ordinary grasp; look_first is that grasp's new recording, or null. Not made again
blind-without.json       {correction id: why} of the listed ones without a usable version
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import other_targets
import numpy as np

E = Path('/mnt/data/lego-planner-takeover')
out, results, where, ordinary, frames = map(Path, sys.argv[1:6])
read = lambda path: json.loads(path.read_text())
wanted, skipped, blind, usual = read(where / 'wanted.json'), read(where / 'skipped.json'), read(frames), read(ordinary / 'use.json')
rows = [row for line in (results / 'rows.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'error' not in row]
by_old, failed = {str(row['old']): row for row in rows}, {str(row['old']): row['why'] for row in read(results / 'failed.json')}
faulty = set((E / 'results/audit/round-4-B/faulty.txt').read_text().split())
reserved, hashes = other_targets.reserved_piles(E / 'data')
use, dropped, without, problems, digests = {}, [], {}, Counter(), {}
for want in wanted:
    row = by_old.get(want['folder'])
    if row is None or row['named']:
        without[want['id']] = 'named by a rule: ' + ', '.join(row['named']) if row else failed.get(want['folder'], 'not done yet')
    if row is None:
        continue
    folder, old = Path(row['folder']), read(Path(want['folder']) / 'trajectory.json')
    doc = read(folder / 'trajectory.json')
    if row['named']:
        dropped.append(doc['recording_id'])
        continue
    with np.load(folder / 'motion.npz') as file, np.load(Path(want['folder']) / 'motion.npz') as before:
        ticks, phases = np.rint(file['time_s'] / doc['control_dt_s']).astype(int), file['tick_phase']
        problems['starts elsewhere'] += not np.allclose(file['body_poses_xyz_wxyz'][0], before['body_poses_xyz_wxyz'][0], atol=1e-5)
    begin = doc['correction']['decision_tick']
    frame = lambda tick: int(np.searchsorted(ticks, tick, side='right')) - 1
    problems['frame of seeing'] += frame(row['seen_tick']) != row['seen_frame']
    problems['reserved or for evaluation'] += doc['pile_id'] in reserved or doc['pile_sha256'] in hashes or bool(doc['correction'].get('use'))
    problems['other pile or piece'] += (doc['pile_id'], doc['command']['phrase'], doc['command']['target_index']) != (old['pile_id'], 'grasp', old['command']['target_index'])
    problems['of a faulty one'] += want['id'] in faulty
    problems['old id'] += old['recording_id'] != want['id']
    problems['old one was not blind'] += want['id'] in blind and not blind[want['id']]['blind']
    digests[doc['recording_id']] = doc['recording_sha256']
    use[doc['recording_id']] = dict(trajectory='/'.join(folder.parts[-2:]), old=want['folder'], old_id=want['id'], old_in_collection=want['id'] in blind, start=frame(begin), seen=row['seen_frame'], closes=frame(begin + int(np.flatnonzero(phases[begin:] == 'close')[0])),
                                    turn=row['turn'], look_height_mm=row['look_height_mm'], looks=row['looks'], pieces=row['pieces'])
problems['twice'] = len(use) - len({row['old_id'] for row in use.values()})
new = {row['old']: key for key, row in usual.items()}
same = {key: dict(ordinary=why.split()[-1], look_first=new.get(why.split()[-1])) for key, why in skipped.items() if why.startswith('same') and '/mnt/' not in why}
write = lambda name, some: (results / name).write_text(''.join(row + '\n' for row in some))
for name, some in (('use.json', use), ('same-as-ordinary.json', same), ('blind-without.json', without)):
    (results / name).write_text(json.dumps(some, indent=0))
write('use.txt', use), write('drop-ids.txt', dropped), write('replaced.txt', [row['old_id'] for row in use.values()])
digest = hashlib.sha256(''.join(f'{key} {digests[key]}\n' for key in sorted(use)).encode()).hexdigest()
(results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
print('checks, all must be 0:', dict(problems))
print(f"{len(use)} to use of {len(wanted)} listed, {sum(row['old_in_collection'] for row in use.values())} of the replaced ones in the collection; named by a rule {len(dropped)}; without {len(without)}:", Counter(why[:60] for why in without.values()).most_common())
print(f"{len(same)} corrections are the same start and piece as an ordinary grasp, {sum(row['look_first'] is not None for row in same.values())} of which has a look-first version; sha256 {digest}")
assert not any(problems.values())
