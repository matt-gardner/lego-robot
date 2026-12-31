"""The parts of the new whole grasps for training: hemmed_make.py's (NAME crowd-rest-N) and elsewhere.py's (NAME elsewhere-N). usage: hemmed_parts.py collect MADE NAME | list NAME

collect  copies what was saved in MADE and no earlier part has into other-commands/NAME/before-lift/trajectories
list     after next_set_audit.py and turned_blind.py: results/NAME/use.txt, kinds.json, frames.json, left-out.txt, sha256.txt. All rules of the audit; only for answers that shoved neighbours farther than 2 mm
         - the limits of hemmed_make.py on how the others move stand in for "moves another" (coordinator, 31 Dec), and
         - "out of place" is measured against the grasp that the ladder chose, as the usual limits find no way to such a piece (coordinator, 31 Dec).
         Nothing may turn before the camera has the piece. At most four grasps a piece, no banned or fixed pile.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from hemmed_make import FAR, MANY
import place_error
from so101 import arm_planner as planner
from so101.grasp_continuation import turn_between
from so101.trajectory_data import load_trajectory
from arrival import with_arrival

load_trajectory = with_arrival(load_trajectory)  # The hand's place is judged where it has arrived, not where the jaws begin.
E = Path('/mnt/data/lego-planner-takeover')
OVER_LEAST, HIGHEST = 1.15, 100


def off_its_plan(folder):
    """Millimetres and degrees between the hand as the jaws begin to close and the grasp it was sent to."""
    recording = load_trajectory(Path(folder), piles=E / 'data/piles', robots=E / 'data/robot')
    begin = recording.doc['correction']['decision_tick']
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    hand, plan = (place_error.ARM.site(np.asarray(q, float)) for q in (recording['tick_joint_positions_rad'][close], recording.doc['correction']['tries'][-1]['grasp_joints']))
    return float(np.linalg.norm(hand[:3] - plan[:3]) * 1e3), float(np.degrees(turn_between(hand[3:], plan[3:])))


def collect(made, name):
    out = E / 'other-commands' / name / 'before-lift' / 'trajectories'
    known = {path.name for path in (E / 'other-commands').glob(f'{name.rpartition("-")[0]}-*/before-lift/trajectories/*/traj_*') if not path.parts[-5].endswith('-try')}  # Folders for trying out the build are never trained on.
    fresh = [path.parent for path in Path(made).glob('all/trajectories/*/*/trajectory.json') if path.parent.name not in known]
    for folder in fresh:
        there = out / folder.parent.name / folder.name
        there.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, there)
        doc = json.loads((there / 'trajectory.json').read_text())
        if not doc['correction'].get('weights'):  # The first ones were made before the training build asked for a name.
            doc['correction']['weights'] = dict(name='planner start')
            (there / 'trajectory.json').write_text(json.dumps(doc))
    for link in ('piles', 'robot', '.rust-pile-flat-index.json'):  # So that the folder can be loaded by itself.
        if not (out.parent / link).is_symlink():
            (out.parent / link).symlink_to(f'../../../data/{link}')
    print(len(fresh), 'new')


def put_down(doc, row):
    """What speaks against the second half of a place, by the rules for places after the lift (dagger_audit.py): let go over 10 mm from the goal or over 10 mm up, a way over twice the shortest, another piece carried along over 80 mm."""
    recording, named, goal = load_trajectory(Path(row['folder']), piles=E / 'data/piles', robots=E / 'data/robot'), [], np.asarray(doc['command']['goal_xy'], float)
    target, phase, poses, told = doc['command']['target_index'], recording['phase'], recording['body_poses_xyz_wxyz'].astype(float), recording['requested_joint_targets_rad'].astype(float)
    cloud = planner.surface_points(recording.pile.part_bytes[target])
    points = lambda pose: cloud @ planner.rotation(pose[3:]).T + pose[:3]
    begin = doc['correction']['decision_tick']
    first = int(np.flatnonzero(phase == 'release')[0])
    let_go, start = points(poses[first, target]), points(poses[0, target])
    off, up = np.linalg.norm(planner.box_centre(let_go)[:2] - goal) * 1e3, (let_go[:, 2].min() - planner.TABLE_Z) * 1e3
    if off > 10 or up > 10:
        named.append('let go too far from the goal')
    report = doc['correction']['tries'][-1]
    hand = place_error.ARM.site(recording['tick_joint_positions_rad'][begin].astype(float))[:3]
    least = np.linalg.norm(hand - planner.box_centre(start)) + np.linalg.norm(planner.box_centre(start)[:2] - goal) + .24
    if report.get('length_mm', 0) > 2e3 * least:
        named.append('way over twice the shortest')
    if report.get('carried_along_mm', 0) > 80:
        named.append('another piece carried along')
    if np.degrees(np.abs(np.diff(told[begin:, :5], axis=0)).max()) / .002 > 180.2:  # The arm's joints; the jaws may open faster.
        named.append('an order over 180 degrees a second')
    return named


def needed_rise(folder):
    """``(passes, numbers)`` of the way rule for hands that begin anywhere (coordinator, 31 Dec), instead of 1.4 times the straight line: the hand's way at most ``OVER_LEAST`` times the way straight up to its highest point, level as an arc
    about the base and straight down from there; the highest point at most ``HIGHEST`` mm over the higher end; once up and once down, reversals up to 3 mm."""
    recording = load_trajectory(Path(folder), piles=E / 'data/piles', robots=E / 'data/robot')
    begin = recording.doc['correction']['decision_tick']
    close = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    hands = np.array([place_error.ARM.site(q.astype(float))[:3] for q in recording['tick_joint_positions_rad'][begin:close + 1:10]]) * 1e3
    pan, out, z = np.unwrap(np.arctan2(hands[:, 1], hands[:, 0])), np.hypot(hands[:, 0], hands[:, 1]), hands[:, 2]
    share, top = np.linspace(0, 1, 100), int(z.argmax())
    pans, outs = pan[0] + (pan[-1] - pan[0]) * share, out[0] + (out[-1] - out[0]) * share
    arc = np.linalg.norm(np.diff(np.c_[outs * np.cos(pans), outs * np.sin(pans)], axis=0), axis=1).sum()
    way, least = np.linalg.norm(np.diff(hands, axis=0), axis=1).sum(), (z[top] - z[0]) + arc + (z[top] - z[-1])
    back = max((np.maximum.accumulate(z[:top + 1]) - z[:top + 1]).max(), (z[top:] - np.minimum.accumulate(z[top:])).max())
    over = z[top] - max(z[0], z[-1])
    return bool(way <= OVER_LEAST * least and over <= HIGHEST and back <= 3), dict(over_least=round(float(way / least), 2), highest_over_ends_mm=round(float(over)), reversal_mm=round(float(back), 1), start_high_mm=round(float(z[0])), swing_deg=round(float(np.degrees(abs(pan[-1] - pan[0])))))


def left_out(doc, row, seen, banned):
    """The rules that speak against a recording."""
    limits = doc['correction']['hemmed']
    named, shoves = ['not measured'] if row is None else list(row['named']), limits['limits']['by'] > planner.TOUCH
    if 'long way round' in named and doc['correction'].get('elsewhere'):
        passes, row['way'] = needed_rise(row['folder'])
        if passes:
            named.remove('long way round')
            row['way']['by_the_new_rule'] = True
    if shoves and row is not None:
        named = [rule for rule in named if rule not in ('moves another', 'out of place')]
        mm, degrees = off_its_plan(row['folder'])
        if mm > 4 or degrees > 10:
            named.append('off its own plan')
    if seen is None or seen.get('seen150') is None:
        named.append('piece never seen before the closing')
    elif abs(seen.get('turn') or 0) >= 15 and abs(seen.get('done150') or 0) > .5:
        named.append('turns before the piece is seen')
    if limits['shift_mm']['largest'][0] > FAR or limits['shift_mm']['moved'] > MANY or limits['held'] and not limits['held']['pressed']:
        named.append('too rough')
    if doc['command']['phrase'] == 'place':
        named += put_down(doc, row)
    if doc['pile_id'] in banned or doc['correction'].get('use') or not doc['correction'].get('made'):
        named.append('not allowed')
    return named


def listed(name):
    results, data = E / 'results' / name, E / 'other-commands' / name / 'before-lift'
    assert not (results / 'CLOSED').exists(), 'closed already'
    place_error.begin(E / 'data')
    rows, sight = ({row['id']: row for row in map(json.loads, (results / file).read_text().splitlines()) if 'error' not in row} for file in ('rows.jsonl', 'sight.jsonl'))
    banned = set(Path(__file__).with_name('banned-any-size.txt').read_text().split())
    docs = {doc['recording_id']: doc for doc in (json.loads(path.read_text()) for path in data.glob('trajectories/*/*/trajectory.json'))}
    why, tasks = {}, Counter()
    by_eye = results / 'taken-out-by-eye.txt'  # From take_out.py.
    eyed = {line.split(' ')[0] for line in by_eye.read_text().splitlines()} if by_eye.exists() else set()
    for key, doc in sorted(docs.items()):
        named, task = left_out(doc, rows.get(key), sight.get(key), banned), (doc['pile_id'], doc['command']['target_index'])
        if key in eyed:
            named.append('taken out by eye')
        if not named and tasks[task] == 4:
            named.append('over 4 of this piece')
        if named:
            why[key] = named
        else:
            tasks[task] += 1
    use, ways = sorted(set(docs) - set(why)), {key: row['way'] for key, row in rows.items() if 'way' in row}
    (results / 'ways.json').write_text(json.dumps({key: dict(way, used=key in use) for key, way in ways.items()}, indent=0))
    print('over 1.4 times the straight way', len(ways), ', of these fine by the rule for a needed rise', sum('by_the_new_rule' in way for way in ways.values()), ', used', sum('by_the_new_rule' in ways[key] for key in use if key in ways))
    for key, way in ways.items():
        print('  ', key[:9], way)
    kinds = {key: docs[key]['correction']['made'] for key in use}
    (results / 'use.txt').write_text(''.join(f'{key}\n' for key in use))
    (results / 'left-out.txt').write_text(''.join(f"{key} {', '.join(named)}\n" for key, named in why.items()))
    (results / 'kinds.json').write_text(json.dumps(kinds, indent=0))
    (results / 'frames.json').write_text(json.dumps({key: dict(seen=sight[key]['seen150'], start=sight[key]['start'], closes=sight[key]['closes'], turn=sight[key].get('turn'), done150=sight[key].get('done150')) for key in use}, indent=0))
    (results / 'use.json').write_text(json.dumps({key: dict(set='before-lift', folder=rows[key]['folder'], trajectory='/'.join(Path(rows[key]['folder']).parts[-2:]), made=kinds[key], pieces=rows[key]['pieces'], turn_deg=rows[key]['start_turn'], closes_s=rows[key]['closes_s']) for key in use}))
    digest = hashlib.sha256(''.join(f"{key} {docs[key]['recording_sha256']}\n" for key in use).encode()).hexdigest()
    (results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    pieces = [rows[key]['pieces'] for key in use]
    print(len(docs), 'recordings,', len(use), 'to use on', len({docs[key]['pile_id'] for key in use}), 'piles; pieces 80+', sum(n >= 80 for n in pieces), ', 40-79', sum(40 <= n < 80 for n in pieces), ', under 40', sum(n < 40 for n in pieces))
    print('left out', Counter(rule for named in why.values() for rule in named).most_common(), '; for one reason only', Counter(named[0] for named in why.values() if len(named) == 1).most_common())
    if use:
        about = [docs[key]['correction'] for key in use]
        shift = [entry['hemmed']['shift_mm'] for entry in about]
        print('kinds', Counter(kinds.values()).most_common())
        print('largest shift 50/75/100%', np.percentile([row['largest'][0] for row in shift], [50, 75, 100]).round(1), 'moved over 5 mm', np.percentile([row['moved'] for row in shift], [50, 75, 100]))
        print('limits used', Counter(json.dumps({k: v if isinstance(v, float) else '..' for k, v in entry['hemmed']['limits'].items()}) for entry in about).most_common())
        print('firmest first', {firm: (sum(entry['hemmed']['firm'] == firm for entry in about), sum(doc['correction']['hemmed']['firm'] == firm for doc in docs.values())) for firm in (True, False)}, '(to use, recorded)')
        print('degrees to turn', np.percentile([abs(sight[key].get('turn') or 0) for key in use], [25, 50, 75]).round(), 'closes after s', np.percentile([rows[key]['closes_s'] for key in use], [10, 50, 90]).round(1))
        far = [(entry.get('elsewhere') or {}).get('radius_m') for entry in about]
        if all(far):
            print('piece away, cm', dict(zip(('13-15', '15-24', '24-28', '28-32'), np.histogram(np.array(far) * 100, [13, 15, 24, 28, 32.01])[0].tolist())))
        goals = [np.linalg.norm(docs[key]['command']['goal_xy']) for key in use if docs[key]['command'].get('goal_xy')]
        if goals:
            print('goal away, cm', dict(zip(('13-15', '15-24', '24-28', '28-32'), np.histogram(np.array(goals) * 100, [12.4, 15, 24, 28, 32.6])[0].tolist())))
    print('sha256', digest)


if __name__ == '__main__':
    collect(*sys.argv[2:]) if sys.argv[1] == 'collect' else listed(sys.argv[2])
