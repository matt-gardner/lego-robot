"""Hand-over of side scenes as single corrections, after next_set_audit.py and turned_blind.py. usage: side_lists.py jobs|lists DATA RESULTS SET [--not-ids USE.txt ...]

jobs    writes RESULTS/jobs.json for turned_blind.py
lists   writes use.txt, frames.json, kinds.json (right, near, far, own, other side), groups.json (recording id: scene), side.json (place, way, shift_mm from the scene's right grasp, beside_mm from the nearest fitting one, own, same_hand),
        stay.txt, drop.txt, sha256.txt and the set's own copy of what is used: SET/trajectories (never changed afterwards)
Left out: what the audit names; barred, guard and reserved piles; a hand that stands right already without another answer of its scene; what an earlier list has (--not-ids).
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from collect_trajectories import reserved_piles
from guard import guard_piles

E = Path('/mnt/data/lego-planner-takeover')


def main():
    what, data, results, out = sys.argv[1], *map(Path, sys.argv[2:5])
    earlier = {line.split()[0] for path in sys.argv[6:] for line in Path(path).read_text().splitlines() if line.strip()}
    rows = {row['id']: row for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()) if 'error' not in row}
    docs = {key: json.loads((Path(row['folder']) / 'trajectory.json').read_text()) for key, row in rows.items()}
    names, hashes = reserved_piles(data)
    barred = set(json.loads(sorted((E / 'other-commands').glob('dagger-*/barred-piles.json'))[-1].read_text())['barred']) | guard_piles(data) | set(names)
    why = {}
    for key, row in rows.items():
        side = docs[key]['correction']['side']
        reason = ', '.join(row['named']) or ('barred pile' if row['pile'] in barred or docs[key]['pile_sha256'] in hashes else '') or ('in an earlier list' if key in earlier else '') or ('another piece moves, no grasp known' if row['no_grasp_known'] else '')
        if not reason and side['place'] not in ('right', 'down turned', 'other piece') and row['start_side'] < 5:
            reason = 'under 5 mm beside'
        if not reason and side['place'] == 'down turned' and abs(row['start_turn']) < 10:
            reason = 'under 10 degrees to turn'
        if reason:
            why[key] = reason
    scenes = defaultdict(list)
    for key in rows:
        if key not in why:
            scenes[docs[key]['correction']['side']['id']].append(key)
    for keys in scenes.values():
        if all(docs[key]['correction']['side']['place'] == 'right' for key in keys):
            why.update({key: 'stands right, alone' for key in keys})
    use = {key: rows[key] for key in rows if key not in why}
    if what == 'jobs':
        (results / 'jobs.json').write_text(json.dumps([dict(id=key, store=out.name, set=row['set'], folder=row['folder']) for key, row in use.items()]))
        return print(len(use), 'to look at')
    sight = {row['id']: row for row in map(json.loads, (results / 'sight.jsonl').read_text().splitlines()) if 'error' not in row}
    why.update({key: 'no frame of sight' for key in use if key not in sight})
    use = {key: row for key, row in use.items() if key in sight}
    for row in use.values():
        there = out / 'trajectories' / '/'.join(Path(row['folder']).parts[-2:])
        if not there.exists():
            partial = there.with_name(there.name + '.partial')
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(row['folder'], partial)
            partial.rename(there)
    extra = {'/'.join(path.parent.parts[-2:]) for path in (out / 'trajectories').glob('*/*/trajectory.json')} - {'/'.join(Path(row['folder']).parts[-2:]) for row in use.values()}
    assert not extra, extra
    marks = {key: docs[key]['correction']['side'] for key in use}
    frames = {key: dict(seen=sight[key].get('seen150'), start=sight[key]['start'], closes=sight[key]['closes'], turn=sight[key].get('turn'), done150=sight[key].get('done150')) for key in use}
    stay = [key for key, row in frames.items() if row['seen'] is not None and row['seen'] <= row['start'] and abs(row['turn'] or 0) <= 3]
    digest = hashlib.sha256(''.join(f"{key} {docs[key]['recording_sha256']}\n" for key in sorted(use)).encode()).hexdigest()
    for name, value in (('frames.json', frames), ('kinds.json', {key: mark['place'] for key, mark in marks.items()}), ('groups.json', {key: mark['id'] for key, mark in marks.items()}),
                        ('side.json', {key: dict({name: mark[name] for name in ('place', 'way', 'shift_mm', 'own', 'same_hand')}, beside_mm=round(rows[key]['start_side'], 1), high_mm=round(rows[key]['start_high'], 1)) for key, mark in marks.items()})):
        (results / name).write_text(json.dumps(value, indent=0))
    for name, lines in (('use.txt', use), ('stay.txt', stay), ('drop.txt', [f'{key} {reason}' for key, reason in why.items()])):
        (results / name).write_text(''.join(line + '\n' for line in lines))
    (results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    size = lambda row: '80+' if row['pieces'] >= 80 else '40-79'
    print(len(rows), 'audited,', len(use), 'to use from', len({row['pile'] for row in use.values()}), 'piles,', len({mark['id'] for mark in marks.values()}), 'scenes;', dict(Counter(map(size, use.values()))), '; own positions', dict(Counter(str(mark['own']) for mark in marks.values())))
    print('left out:', Counter(why.values()).most_common(8))
    for place in ('right', 'near', 'far', 'own', 'other side', 'down beside', 'down turned', 'other piece'):
        some = [use[key] for key in use if marks[key]['place'] == place]
        if some:
            q = lambda name: np.percentile([row[name] for row in some], [10, 50, 90]).round(1).tolist()
            print(f"  {place:10} {len(some):3}; beside {q('start_side')} mm, high {q('start_high')} mm, turn {q('start_turn')}, closes after {q('closes_s')} s; {dict(Counter(row['kind'] for row in some))}")
    turns = {place: [use[key]['start_turn'] * (1 if (frames[key]['turn'] or 0) >= 0 else -1) for key in use if marks[key]['place'] == place] for place in ('down beside', 'down turned')}
    print('10 degrees or more to turn, one way / the other:', {place: (sum(value >= 10 for value in values), sum(value <= -10 for value in values), len(values)) for place, values in turns.items() if values})
    moved = [use[key]['start_side'] for key in use if marks[key]['place'] != 'right']
    print('15 to 35 mm beside:', sum(15 <= value <= 36 for value in moved), 'of', len(moved), '; along', sum(marks[key]['way'] == 'along' for key in use if marks[key]['place'] != 'right'), '; not in view at the start', sum(row['seen'] is None or row['seen'] > row['start'] for row in frames.values()))
    print('sha256', digest)


if __name__ == '__main__':
    main()
