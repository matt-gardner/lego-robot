"""The hand-over of the look-first grasps to training. usage: look_first_handover.py OUT RESULTS_DIR FRAMES.json JOBS.json LIST

After look_first_audit.py. FRAMES and JOBS: frames-<revision>.json and jobs.json of turned_blind.py for the ordinary collection; LIST: the starts, pile/trajectory. Writes into RESULTS_DIR
use.json       for every new recording that no rule names: {recording_id: {trajectory, old, old_id, old_was_blind, seen, start, closes, look_height_mm, looks}}; frames count as in the collections' segments
use.txt, drop-ids.txt            the recording ids to use, and those that a rule names
replaced.txt   ids of ordinary recordings that have a usable look-first version
blind-without.json / .txt        ids of ordinary recordings that turn blind and have none, and why; not-blind-without.txt: the others
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import other_targets
import numpy as np

DATA = Path('/mnt/data/lego-planner-takeover/data')
out, results, frames, jobs, names = map(Path, sys.argv[1:6])
frames_path = frames
known, frames = {row['folder']: row for line in (results / 'rows.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'error' not in row}, json.loads(frames.read_text())
ids = {'/'.join(Path(job['folder']).parts[-2:]): job['id'] for job in json.loads(jobs.read_text()) if job['id'] in frames}
failed = {row['old']: row['why'] for row in json.loads((results / 'failed.json').read_text())}
use, dropped, replaced, without = {}, [], [], {}
by_old = {row['old']: row for row in known.values()}
for name in names.read_text().split():
    row, old_id = by_old.get(name), ids[name]
    if row is None or row['named']:
        without[old_id] = 'named by a rule: ' + ', '.join(row['named']) if row else failed.get(name, 'not done yet')
    if row is None:
        continue
    folder = Path(row['folder'])
    doc = json.loads((folder / 'trajectory.json').read_text())
    if row['named']:
        dropped.append(doc['recording_id'])
        continue
    with np.load(folder / 'motion.npz') as file:
        ticks, phases = np.rint(file['time_s'] / doc['control_dt_s']).astype(int), file['tick_phase']
    begin = doc['correction']['decision_tick']
    frame = lambda tick: int(np.searchsorted(ticks, tick, side='right')) - 1
    assert frame(row['seen_tick']) == row['seen_frame'], name
    use[doc['recording_id']] = dict(trajectory='/'.join(folder.parts[-2:]), old=name, old_id=old_id, old_was_blind=frames[old_id]['blind'], start=frame(begin), seen=row['seen_frame'], closes=frame(begin + int(np.flatnonzero(phases[begin:] == 'close')[0])),
                                    turn=row['turn'], look_height_mm=row['look_height_mm'], looks=row['looks'], pieces=row['pieces'])
    replaced.append(old_id)
blind = {key: why for key, why in without.items() if frames[key]['blind']}
write = lambda name, rows: (results / name).write_text(''.join(row + '\n' for row in rows))
(results / 'use.json').write_text(json.dumps(use, indent=0))
(results / 'blind-without.json').write_text(json.dumps(blind, indent=0))
write('use.txt', use), write('drop-ids.txt', dropped), write('replaced.txt', replaced), write('blind-without.txt', blind), write('not-blind-without.txt', [key for key in without if key not in blind])
assert not {Path(row['trajectory']).name for row in use.values()} & {Path(name).name for name in names.read_text().split()} and len(use) + len(without) == len(names.read_text().split())
# One version of each start, and nothing from a pile that is kept for validation or evaluation.
twice = [old for old, count in Counter(row['old'] for row in use.values()).items() if count > 1]
reserved, hashes = other_targets.reserved_piles(DATA)
docs = {key: json.loads((out / 'trajectories' / row['trajectory'] / 'trajectory.json').read_text()) for key, row in use.items()}
wrong = [key for key, doc in docs.items() if doc['pile_id'] in reserved or doc['pile_sha256'] in hashes or doc['correction'].get('use') or doc['pile_id'] != use[key]['old'].split('/')[0] or doc['command']['phrase'] != 'grasp']
held = json.loads((frames_path.parent / f'{frames_path.stem}-heldout.json').read_text())
held_ids = set(held) & ({row['old_id'] for row in use.values()} | set(replaced))
targets = [key for key, doc in docs.items() if doc['command']['target_index'] != json.loads((DATA / 'trajectories' / use[key]['old'] / 'trajectory.json').read_text())['command']['target_index']]
digest = hashlib.sha256(''.join(f"{key} {docs[key]['recording_sha256']}\n" for key in sorted(use)).encode()).hexdigest()
(results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
print(f'started twice {len(twice)}; from a reserved pile or marked for evaluation {len(wrong)}; held-out grasps among them {len(held_ids)} of {len(held)}; another piece than the old one {len(targets)}; piles {len({doc["pile_id"] for doc in docs.values()})}; sha256 {digest}')
assert not twice and not wrong and not held_ids and not targets
print(f"{len(use)} to use, {sum(row['old_was_blind'] for row in use.values())} in place of blind ones; named by a rule {len(dropped)}")
print(f"blind without a look-first version: {len(blind)} of {sum(frames[ids[name]]['blind'] for name in names.read_text().split())}", Counter(why[:60] for why in blind.values()).most_common())
print('others without:', len(without) - len(blind))
