"""The parts of the new hemmed-in grasps for training. usage: hemmed_parts.py collect MADE N | list N

collect  copies what hemmed_make.py saved and no earlier part has into other-commands/crowd-rest-N/before-lift/trajectories
list     after next_set_audit.py and turned_blind.py: results/crowd-rest-N/use.txt, kinds.json, frames.json, too-rough or otherwise left out in left-out.txt, sha256.txt. All rules of the audit but "moves another", for which the limits of
         hemmed_make.py stand in (coordinator, 31 Dec); and nothing may turn before the camera has the piece. At most four grasps a piece, no banned or fixed pile.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from hemmed_make import FAR, MADE, MANY
import place_error
from so101.grasp_continuation import turn_between
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
OWN_PLACE = '--own-place' in sys.argv  # "Out of place" against the grasp that the ladder chose, not against the nearest one under the usual limits, which find no way to these pieces.


def off_its_plan(folder):
    """Millimetres and degrees between the hand as the jaws begin to close and the grasp it was sent to."""
    recording = load_trajectory(Path(folder), piles=E / 'data/piles', robots=E / 'data/robot')
    begin = recording.doc['correction']['decision_tick']
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    hand, plan = (place_error.ARM.site(np.asarray(q, float)) for q in (recording['tick_joint_positions_rad'][close], recording.doc['correction']['tries'][-1]['grasp_joints']))
    return float(np.linalg.norm(hand[:3] - plan[:3]) * 1e3), float(np.degrees(turn_between(hand[3:], plan[3:])))


def main():
    if sys.argv[1] == 'collect':
        out = E / 'other-commands' / f'crowd-rest-{sys.argv[3]}' / 'before-lift' / 'trajectories'
        known = {path.name for path in (E / 'other-commands').glob('crowd-rest-*/before-lift/trajectories/*/traj_*')}
        fresh = [path.parent for path in Path(sys.argv[2]).glob('all/trajectories/*/*/trajectory.json') if path.parent.name not in known]
        for folder in fresh:
            there = out / folder.parent.name / folder.name
            there.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folder, there)
        print(len(fresh), 'new')
        return
    name = f'crowd-rest-{sys.argv[2]}'
    results, data = E / 'results' / name, E / 'other-commands' / name / 'before-lift'
    assert not (results / 'CLOSED').exists(), 'closed already'
    rows = {row['id']: row for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()) if 'error' not in row}
    sight = {row['id']: row for row in map(json.loads, (results / 'sight.jsonl').read_text().splitlines()) if 'error' not in row}
    banned = set((E / 'work/turn-15/skip-further.txt').read_text().split()) | set((E / 'work/displaced/test-piles.txt').read_text().split())
    docs = {doc['recording_id']: doc for doc in (json.loads(path.read_text()) for path in data.glob('trajectories/*/*/trajectory.json'))}
    why, tasks = {}, Counter()
    place_error.begin(E / 'data')
    for key, doc in sorted(docs.items()):
        row, seen, limits = rows.get(key), sight.get(key), doc['correction']['hemmed']
        named = ['not measured'] if row is None else [rule for rule in row['named'] if rule != 'moves another']
        if 'out of place' in named and OWN_PLACE:
            named.remove('out of place')
            mm, degrees = off_its_plan(rows[key]['folder'])
            if mm > 4 or degrees > 10:
                named.append('off its own plan')
        if seen is None or seen.get('seen150') is None:
            named.append('piece never seen before the closing')
        elif abs(seen.get('turn') or 0) >= 15 and abs(seen.get('done150') or 0) > .5:
            named.append('turns before the piece is seen')
        if limits['shift_mm']['largest'][0] > FAR or limits['shift_mm']['moved'] > MANY or not limits['held']['pressed']:
            named.append('too rough')
        if doc['pile_id'] in banned or doc['correction'].get('use') or doc['correction']['made'] != MADE:
            named.append('not allowed')
        if not named and tasks[doc['pile_id'], doc['command']['target_index']] == 4:
            named.append('over 4 of this piece')
        if named:
            why[key] = named
        else:
            tasks[doc['pile_id'], doc['command']['target_index']] += 1
    use = sorted(set(docs) - set(why))
    (results / 'use.txt').write_text(''.join(f'{key}\n' for key in use))
    (results / 'left-out.txt').write_text(''.join(f"{key} {', '.join(named)}\n" for key, named in why.items()))
    (results / 'kinds.json').write_text(json.dumps({key: MADE for key in use}, indent=0))
    (results / 'frames.json').write_text(json.dumps({key: dict(seen=sight[key]['seen150'], start=sight[key]['start'], closes=sight[key]['closes'], turn=sight[key].get('turn'), done150=sight[key].get('done150')) for key in use}, indent=0))
    (results / 'use.json').write_text(json.dumps({key: dict(set='before-lift', folder=rows[key]['folder'], trajectory='/'.join(Path(rows[key]['folder']).parts[-2:]), made=MADE, pieces=rows[key]['pieces'], turn_deg=rows[key]['start_turn'], closes_s=rows[key]['closes_s']) for key in use}))
    digest = hashlib.sha256(''.join(f"{key} {docs[key]['recording_sha256']}\n" for key in use).encode()).hexdigest()
    (results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    print(len(docs), 'recordings,', len(use), 'to use on', len({docs[key]['pile_id'] for key in use}), 'piles,', sum(rows[key]['pieces'] >= 80 for key in use), 'of 80+; left out', Counter(rule for named in why.values() for rule in named).most_common())
    if use:
        shift = [docs[key]['correction']['hemmed']['shift_mm'] for key in use]
        print('largest shift 50/75/100%', np.percentile([row['largest'][0] for row in shift], [50, 75, 100]).round(1), 'moved over 5 mm', np.percentile([row['moved'] for row in shift], [50, 75, 100]), '; median shift, largest', max(row['median'] for row in shift))
        print('limits used', Counter(json.dumps({k: v if isinstance(v, float) else '..' for k, v in docs[key]['correction']['hemmed']['limits'].items()}) for key in use).most_common())
        print('firmest first', {firm: (sum(docs[key]['correction']['hemmed']['firm'] == firm for key in use), sum(doc['correction']['hemmed']['firm'] == firm for doc in docs.values())) for firm in (True, False)}, '(to use, recorded)')
        print('degrees to turn', np.percentile([abs(sight[key].get('turn') or 0) for key in use], [25, 50, 75]).round(), 'closes after s', np.percentile([rows[key]['closes_s'] for key in use], [10, 50, 90]).round(1))
    print('sha256', digest)


if __name__ == '__main__':
    main()
