"""The turned scenes that passed today's audit, for training. usage: r4_scenes.py DATA AUDIT_DIR LEAVE_OUT.json OUT.json SET [SET ...] [--part K/N]      SET: folder of a published set, or of turn_data.py's OUT (its ``all``)

--part K/N first: asks the pixels of its share of the usable recordings, into AUDIT_DIR/pixels-K.jsonl (goes on where it stopped). Without it: joins all.
scenes     {set, pile, scene, target, recordings: [{id, folder, stay (true, or false for turn), need_deg (signed, change of the wrist roll the answer makes until its jaws close), angle_deg (how the piece lies turned), closes_s, pixels, in_view}]}
stay       the answer turns the wrist at most 8 degrees until it closes; turn: at least 15. What is between is dropped, as neither.
A scene stays only with one stay and one turn answer, all in view (150 pixels of 320x240 at the decision, and at least 80% of its surface points inside the picture). With --turns: with two answers at least 15 degrees apart, stay or not.
With --small (turn_data.py --small, a hand that is nearly right): nothing is dropped as neither; stay is at most 4 degrees; a scene needs two answers at least 6 degrees apart, at least one of them a turn.
With --alone (turn_data.py --alone): single answers of at most 4 degrees, in a list of their own.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import place_error
import numpy as np

import other_targets
import height_readable
from inside_picture import LEAST, inside
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

STAY, TURN, SEEN = 8., 15., 150
SMALL_STAY, SMALL_APART = 4., 6.


def main():
    words = [word for word in sys.argv[1:] if word not in ('--turns', '--small', '--alone')]
    part = words[words.index('--part') + 1] if '--part' in words else None
    if part:
        del words[words.index('--part'):words.index('--part') + 2]
    data, audit, leave, out, sets = Path(words[0]), Path(words[1]), Path(words[2]), Path(words[3]), [Path(word) for word in words[4:]]
    rows = {row['folder']: row for row in map(json.loads, (audit / 'rows.jsonl').read_text().splitlines()) if 'error' not in row}
    usable = sorted(folder for folder, row in rows.items() if not row['named'])
    if part:
        place_error.begin(data)
        k, n = map(int, part.split('/'))
        path = audit / f'pixels-{k}.jsonl'
        done = {json.loads(line)['folder'] for file in audit.glob('pixels-*.jsonl') for line in file.read_text().splitlines()}
        with path.open('a') as file:
            for folder in usable[k::n]:
                if folder in done:
                    continue
                recording = load_trajectory(Path(folder), piles=data / 'piles', robots=data / 'robot')
                begin, target = recording.doc['correction']['decision_tick'], recording.command['target_index']
                poses = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording.observation_ticks, begin, side='right')) - 1].astype(float)
                pixels = planner.WristViewAside(place_error.ARM, planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)).each_pixels([(recording['tick_joint_positions_rad'][begin].astype(float), poses)], target)[0]
                file.write(json.dumps(dict(folder=folder, pixels=int(pixels) // 4)) + '\n')
                file.flush()
        return
    height_readable.begin(data)
    pixels = {row['folder']: row['pixels'] for file in audit.glob('pixels-*.jsonl') for row in map(json.loads, file.read_text().splitlines())}
    names, hashes = other_targets.reserved_piles(data)
    names = set(names) | {pile for some in json.loads((data / 'sft/held_piles.json').read_text()).values() for pile in some}
    tests = data.parent / 'other-commands/r1-compare'
    tested = {json.loads(line)['pile'] for name in ('106-winner-a', 'whole-winner') for line in (tests / name / 'attempts.jsonl').read_text().splitlines()}  # Names of piles only.
    tested |= {path.name for path in (data.parent / 'other-commands/EVALUATION-ONLY-test-29-piles/data/trajectories').glob('pile_*')}
    left = {(name, row['id']): row['why'] for name, some in json.loads(leave.read_text())['leave_out'].items() for row in some}
    scenes, dropped = defaultdict(list), []
    drop = lambda row, why: dropped.append(dict(id=row['id'], set=row['set'], why=why))
    for folder, row in rows.items():
        path = Path(folder)
        doc = json.loads((path / 'trajectory.json').read_text())
        if row['pile'] in names or doc['pile_sha256'] in hashes or row['pile'] in tested:
            drop(row, 'pile of a test, held or validation')
        elif row['named']:
            drop(row, ', '.join(row['named']))
        elif (row['set'], path.name) in left:
            drop(row, left[row['set'], path.name])
        elif pixels.get(folder) is None:
            drop(row, 'pixels not asked yet')
        elif pixels[folder] < SEEN:
            drop(row, 'piece not in view at the decision')
        elif inside(load_trajectory(path, piles=data / 'piles', robots=data / 'robot'), doc['correction']['decision_tick'], row['target']) < LEAST:
            drop(row, 'piece cut off by the edge of the picture')
        elif '--small' not in sys.argv and STAY < row['start_turn'] < TURN:
            drop(row, 'neither stay nor turn (8 to 15 degrees)')
        else:
            with np.load(path / 'motion.npz') as motion:
                begin, told, phases, joints = doc['correction']['decision_tick'], motion['requested_joint_targets_rad'], motion['tick_phase'], motion['tick_joint_positions_rad']
            close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
            made = doc['correction'].get('turned') or doc['correction']['turned_hand']
            scenes[row['set'], row['pile'], made['id'], row['target']].append((row, dict(id=row['id'], folder=folder, stay=row['start_turn'] <= (SMALL_STAY if {'--small', '--alone'} & set(sys.argv) else STAY), need_deg=round(float(np.degrees(told[close, 4] - joints[begin][4])), 1), angle_deg=made['angle_deg'], turned='hand' if doc['correction'].get('turned_hand') else 'piece', closes_s=round(row['closes_s'], 2), pixels=pixels[folder], in_view=True)))
    good = []
    for (name, pile, scene, target), some in sorted(scenes.items()):
        if '--turns' in sys.argv:  # Without a stay: at least two answers that turn 15 degrees apart.
            turns = [entry['need_deg'] for _, entry in some]
            if max(turns) - min(turns) < TURN:
                for row, entry in some:
                    drop(row, 'its scene has no second, different answer left')
                continue
        elif '--alone' in sys.argv:
            for row, entry in some:
                if not entry['stay']:
                    drop(row, 'does not stay')
            some = [pair for pair in some if pair[1]['stay']]
            if not some:
                continue
        elif '--small' in sys.argv:
            turns = [entry['need_deg'] for _, entry in some]
            if all(entry['stay'] for _, entry in some) or max(turns) - min(turns) < SMALL_APART:
                for row, entry in some:
                    drop(row, 'its scene has no second, different answer left')
                continue
        elif len({entry['stay'] for _, entry in some}) < 2:
            for row, entry in some:
                drop(row, 'its scene has no ' + ('turn' if entry['stay'] else 'stay') + ' answer left')
            continue
        good.append(dict(set=name, pile=pile, scene=scene, target=target, recordings=[entry for _, entry in some]))
    reasons = Counter(row['why'] for row in dropped)
    out.write_text(json.dumps(dict(rules=__doc__, scenes=good, dropped=dropped, dropped_counts=dict(reasons.most_common())), indent=0))
    print(f"{len(rows)} audited, {len(good)} scenes with {sum(len(scene['recordings']) for scene in good)} recordings from {len({scene['pile'] for scene in good})} piles; dropped {len(dropped)}: {reasons.most_common(14)}")
    if '--alone' in sys.argv:
        return
    for name in sorted({scene['set'] for scene in good}):
        some = [entry for scene in good if scene['set'] == name for entry in scene['recordings']]
        turns, stays = [entry for entry in some if not entry['stay']], [entry for entry in some if entry['stay']]
        print(f"  {name}: {sum(scene['set'] == name for scene in good)} scenes, {len({scene['pile'] for scene in good if scene['set'] == name})} piles, stay {len(stays)} (closes after {np.median([entry['closes_s'] for entry in stays]):.2f} s), turn {len(turns)} ({np.median([abs(entry['need_deg']) for entry in turns]):.0f} degrees, left {np.mean([entry['need_deg'] > 0 for entry in turns]):.0%}, closes after {np.median([entry['closes_s'] for entry in turns]):.2f} s)")


if __name__ == '__main__':
    main()
