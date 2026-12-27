"""The displaced and blocked hands as ONE set for training, after next_set_audit.py. usage: next_set_handover.py collect RESULTS_DIR OUT_SET JOBS.json
                                                                                                             next_set_handover.py lists RESULTS_DIR OUT_SET FRAMES.jsonl

collect   copies the usable recordings into OUT_SET/trajectories (a new folder; nothing is ever taken out of it) and writes the job list for turned_blind.py run
lists     writes into RESULTS_DIR frames.json {recording id: {seen, start, closes}} for every grasp of the set, stay.txt (piece in view from the start and at most 3 degrees to turn), leave-out.txt (empty unless something is wrong), sha256.txt;
          stops if a recording has no row, twice the same start, or a pile that is kept for validation
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

import other_targets

DATA, STAYS = Path('/mnt/data/lego-planner-takeover/data'), 3.


def main():
    what, results, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    use = json.loads((results / 'use.json').read_text())
    if what in ('collect', 'jobs'):  # ``jobs``: the set is used where it lies, so nothing is copied.
        jobs = []
        for key, row in use.items():
            there = out / 'trajectories' / row['trajectory']
            if what == 'collect' and not there.exists():
                partial = there.with_name(there.name + '.partial')
                shutil.rmtree(partial, ignore_errors=True)
                shutil.copytree(Path(row['folder']), partial)
                partial.rename(there)
            jobs.append(dict(id=key, store=out.name, set=row['set'], folder=str(there)))
        Path(sys.argv[4]).write_text(json.dumps(jobs))
        if what == 'jobs':
            return
        extra = {'/'.join(path.parent.parts[-2:]) for path in (out / 'trajectories').glob('*/*/trajectory.json')} - {row['trajectory'] for row in use.values()}
        print(len(jobs), 'in', out, '; there but not listed', len(extra))
        assert not extra
        return
    rows = {row['id']: row for line in Path(sys.argv[4]).read_text().splitlines() for row in [json.loads(line)] if 'error' not in row}
    missing = [key for key in use if key not in rows]
    if '--ready' in sys.argv:  # A round that must end now: what has no frame of sight yet waits for the next one.
        print('not ready, left for the next round:', len(missing))
        use, missing = {key: row for key, row in use.items() if key in rows}, []
        (results / 'use.txt').write_text(''.join(key + '\n' for key in use))
    frames = {key: dict(seen=rows[key].get('seen150'), start=rows[key]['start'], closes=rows[key]['closes'], turn=rows[key].get('turn'), done150=rows[key].get('done150')) for key in use if key in rows}  # done150: degrees of roll from start to seen, signed like turn; up to the closing if never seen.
    (results / 'frames.json').write_text(json.dumps(frames, indent=0))
    docs = {key: json.loads((out / 'trajectories' / row['trajectory'] / 'trajectory.json').read_text()) for key, row in use.items()}
    names, hashes = other_targets.reserved_piles(DATA)
    wrong = [key for key, doc in docs.items() if doc['pile_id'] in names or doc['pile_sha256'] in hashes or doc['correction'].get('use') or doc['command']['phrase'] not in ('grasp', 'place') or doc['recording_id'] != key or not doc['correction'].get('same_state', {}).get('id')]
    twice = [key for key, count in Counter(doc['correction']['same_state']['id'] for doc in docs.values()).items() if count > 1]
    unseen = [key for key, row in frames.items() if row['seen'] is None or row['seen'] > row['start']]
    stay = [key for key, row in frames.items() if key not in unseen and abs(row['turn'] or 0) <= STAYS]
    turns = np.array([abs(row['turn'] or 0) for row in frames.values()])
    (results / 'stay.txt').write_text(''.join(key + '\n' for key in stay))
    part = {key: row['made'] if row['made'].startswith('own') else next(word for word in row['set'].split('-') if word in ('A', 'B', 'C', 'C2', 'D', 'E', 'own')) for key, row in use.items()}
    (results / 'kinds.json').write_text(json.dumps(part, indent=0))  # So that training can draw the parts evenly.
    print('parts', dict(Counter(part.values())))
    (results / 'leave-out.txt').write_text(''.join(key + '\n' for key in wrong))
    digest = hashlib.sha256(''.join(f"{key} {docs[key]['recording_sha256']}\n" for key in sorted(use)).encode()).hexdigest()
    (results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    print(f'{len(use)} recordings, {len({doc["pile_id"] for doc in docs.values()})} piles, {len({(doc["pile_id"], doc["command"]["target_index"]) for doc in docs.values()})} pieces; without a frame of sight row {len(missing)}, wrong {len(wrong)}, same start twice {len(twice)}')
    if not use:
        return
    print(f'piece not yet in view at the start {len(unseen)}; STAY (in view, up to {STAYS:.0f} degrees to turn) {len(stay)} = {len(stay) / len(use):.0%}; 3 to 15 degrees {np.mean((turns > 3) & (turns < 15)):.0%}, 15 or more {np.mean(turns >= 15):.0%}')
    for name, count in sorted(Counter(row['set'] for row in use.values()).items()):
        some = [key for key, row in use.items() if row['set'] == name]
        print(f"  {name}: {count}, stay {len(set(some) & set(stay))}, 15 degrees or more {sum(abs(frames[key]['turn'] or 0) >= 15 for key in some if key in frames)}; {Counter(use[key]['made'] for key in some).most_common()}")
    print('sha256', digest)
    assert not missing and not wrong and not twice


if __name__ == '__main__':
    main()
