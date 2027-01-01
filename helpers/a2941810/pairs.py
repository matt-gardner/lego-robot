"""Pairs from one recording that differ in what counts: hand gone and still leaving, once with the piece 8-25 mm short of the goal (the plan comes back), once with it at the goal (the plan goes home). For draws.py (PAIRS a step). Only windows whose hand moves away in the last pictures: a hand already coming back would give the answer away (motion_sign.py: a third of the short ones).
usage: pairs.py round-rlN      -> pairs.json {recording: [[short key, done key, ...]]}, CPU"""
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

W = Path(__file__).parent


def read(name):
    found = json.loads((W / 'pairs.json').read_text()) if (W / 'pairs.json').exists() else {}
    if found.get('set') != name:
        raise ValueError(f'pairs.json is for {found.get("set")}, not {name}: run pairs.py {name}')
    return found['pairs']


if __name__ == '__main__':
    sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
    from so101.control_model.rolling_resident import Snapshot
    from so101.trajectory_data import load_trajectory
    from push_panel import hand

    C = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / sys.argv[1]
    s = Snapshot(C / 'sft')
    R, keys, pairs, why, shown = s.view.report['recordings'], {}, {}, Counter(), []
    for key, (_, _, segment, _, _) in s.data.items():
        rid = s.segments[segment][0]['recording_id']
        if R[rid]['command'] == 'push':
            keys.setdefault(rid, {})[int(key.rsplit(':', 1)[1])] = key
    # One state with two goals (05e6eddd's two-goals-*, coordinator Dec 30 18:50Z): everything up to the decision is the same to the bit, only the goal differs. Once there are ENOUGH, they alone are the pairs.
    states = {}
    for rid, own in keys.items():
        t = load_trajectory(C / 'trajectories' / R[rid]['trajectory'])
        state = (t.doc.get('correction') or {}).get('same_state') or {}
        frame = s.view.report['corrections'][rid]['decision_frame']
        if state.get('id') and frame in own:
            piece, joints = np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3], np.asarray(t['joint_positions_rad'])
            now, later = (np.linalg.norm(hand(joints[f]) - piece[f]) for f in (frame, min(frame + 50, len(joints) - 1)))
            states.setdefault(state['id'], []).append((rid, own[frame], now, later - now, np.asarray(t.command['goal_xy'], float)))
    same = {}
    for name, own in states.items():
        back, away = [x for x in own if x[2] >= .10 and x[3] < -.02], [x for x in own if x[2] >= .10 and x[3] > -.005]
        for x in back:
            others = [y[1] for y in away if np.linalg.norm(x[4] - y[4]) >= .008]
            if others:
                same.setdefault(name, []).append([x[1], *others])
    print('SAME STATE, TWO GOALS:', len(same), 'states on', len({n.split('-')[1] for n in same}), 'piles of', len(states), 'states with an id')
    # Hand still at the piece (05e6eddd's at-piece-*, Dec 31): it goes on pushing for the one goal, and for the other it leaves or pushes another way.
    near, kinds = {}, Counter()
    for name, own in states.items():
        if not re.search(r'-(short|aside)-\d', name):  # Only the states made for this (at-piece-batch-*). About 960 older ones, two pushes from one state while the hand is at the piece, would leave the new ones one turn in 17.
            continue
        close = [x for x in own if x[2] < .08]
        for x in close:
            others = [y for y in close if np.linalg.norm(x[4] - y[4]) >= .008 and ('-aside-' in name or x[3] <= .02 and (y[3] > .03 or y[3] <= .02))]  # Two directions: both push, wherever the hand is after 1.7 s.  # A push may lift and set down again first: 71 of 72 are at most 2 cm farther after 1.7 s, those that leave 3.5 cm and more.
            if others:
                near.setdefault('near:' + name, []).append([x[1], *(y[1] for y in others)])
                kinds.update('leaves' if y[3] > .03 else 'another way' for y in others)
    print('AT THE PIECE, TWO GOALS:', len(near), 'states on', len({n.split('-')[1] for n in near}), 'piles', dict(kinds), '| no pair', sum(any(x[2] < .08 for x in own) and 'near:' + name not in near for name, own in states.items()))
    same_far, same = same, {**same, **near}
    pairs = dict(same)  # Fewer: together with the pairs from two moments, each as often as the others.
    if len(same_far) >= int(os.environ.get('ENOUGH', 30)):  # Coordinator, Dec 30 19:20Z: from the first batch on they alone; the pairs from two moments taught to come back whatever the goal.
        keys = {}
    for rid, own in sorted(keys.items()):
        t = load_trajectory(C / 'trajectories' / R[rid]['trajectory'])
        piece = np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3]
        left = 1000 * np.linalg.norm(piece[:, :2] - np.asarray(t.command['goal_xy'], float), axis=1)
        there = [f for f in sorted(own) if 8 < left[f] <= 25 or left[f] <= 6]
        if not any(left[f] > 8 for f in there) or not any(left[f] <= 6 for f in there):
            why['not both'] += 1
            continue
        joints = np.asarray(t['joint_positions_rad'])
        place = np.array([hand(j) for j in joints])
        far = np.linalg.norm(place - piece, axis=1)
        moves = lambda f: 1000 * (place[f] - place[max(f - 3, 0)]) / 3  # mm a picture
        short, done = [], []
        for f in there:
            before, later = max(f - 3, 0), min(f + 50, len(far) - 1)
            if far[f] < .08 or f - before < 3 or (far[f] - far[before]) / 3 < .0005:  # Gone, and still leaving.
                continue
            if left[f] > 8 and far[later] < far[f] - .02:
                short.append(f)
            elif left[f] <= 6 and far[later] > far[f] + .02 and f > min(g for g in there if left[g] <= 6):
                done.append(f)
        found = []
        for f in short:
            near = [g for g in done if abs(far[g] - far[f]) <= .03]
            why['short windows with a done one at that distance'] += bool(near)
            # As fast and rising as fast (Dec 30 18:45Z): the hand was slower in the short ones, 7.4 to 9.6 mm a picture, and that alone told 78% of them apart (pair_panel.py; the goal was not used at all).
            near = [g for g in near if abs(np.linalg.norm(moves(g)) - np.linalg.norm(moves(f))) <= 1.5 and abs(moves(g)[2] - moves(f)[2]) <= 1.5]
            if near:
                found.append([own[f], *[own[g] for g in near]])
                shown.append((100 * far[f], left[f], np.median([left[g] for g in near]), len(near), np.linalg.norm(moves(f)), np.median([np.linalg.norm(moves(g)) for g in near])))
        why['pairs' if found else 'no short one still leaving' if not short else 'no done one at that distance'] += 1
        if found:
            pairs[rid] = found
    part = W / 'pairs.part'
    part.write_text(json.dumps(dict(set=sys.argv[1], pairs=pairs)))
    part.replace(W / 'pairs.json')
    if not shown:
        print('PAIRS', sys.argv[1], len(pairs), 'states with two goals, nothing else')
        sys.exit()
    shown = np.array(shown)
    print('PAIRS', sys.argv[1], len(pairs), 'recordings or states on', len({R[r]['trajectory'].split('/')[0] for r in pairs if r in R}), 'piles besides', len(same), 'states with two goals,', len(shown), 'short windows | hand cm', np.percentile(shown[:, 0], [10, 50, 90]).round(1).tolist(), '| short by mm', np.percentile(shown[:, 1], [10, 50, 90]).round(1).tolist(), '| done, off by mm', np.percentile(shown[:, 2], [10, 50, 90]).round(1).tolist(), '| mm a picture, short', np.percentile(shown[:, 4], [10, 50, 90]).round(1).tolist(), 'done', np.percentile(shown[:, 5], [10, 50, 90]).round(1).tolist(), dict(why))
