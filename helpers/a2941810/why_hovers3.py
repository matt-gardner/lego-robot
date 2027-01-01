"""Matt's tries beside our own from rest (practice-3 places, practice-4 grasps): how long the hand stands at the piece, whether the jaws shut there, and when a plan would shut them."""
import json
import os
from pathlib import Path

import numpy as np

import why_hovers as h
from push_panel import hand

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def look(joints, bodies, own):
    point = np.array([hand(j) for j in joints])
    piece = bodies[:, own, :3]
    side, up, jaw = np.linalg.norm((point - piece)[:, :2], axis=1), point[:, 2] - piece[:, 2], joints[:, 5]
    lifted = np.flatnonzero(piece[:, 2] > piece[0, 2] + .015)
    end = lifted[0] if len(lifted) else len(jaw)
    near = (side[:end] < .03) & (up[:end] < .035)
    shuts = int(((jaw[1:end] < jaw[:end - 1] - .004) & near[1:]).sum() > 0) and sum(1 for f in range(15, end) if near[f] and jaw[f] < jaw[f - 15] - .15 and not jaw[f - 1] < jaw[max(f - 16, 0)] - .15)
    return dict(first_near_s=round(float(np.flatnonzero(near)[0] / 30), 1) if near.any() else None, near_s=round(float(near.sum() / 30), 1), shuts=int(shuts), lifted=bool(len(lifted)), jaw_near=np.round(np.percentile(jaw[:end][near], [10, 50, 90]), 2).tolist() if near.any() else None, length_s=round(len(jaw) / 30, 1))


for name in sorted({f.name[9:] for f in h.PLAYS.glob('20261231-08*')}):
    folder = h.PLAYS / f'20261231-{name}'
    play = json.loads((folder / 'play.json').read_text())
    if play['model'] == 'planner' or not play.get('ended'):
        continue
    m = np.load(folder / 'motion.npz')
    e = play['ended']
    print(name, play['weights'], e['command'], e.get('success'), e.get('failure'), '|', e.get('furthest'), look(np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float), e['target']))
for folder, command in (('practice-4', 'grasp'), ('practice-3', 'place')):
    rows = [json.loads(line) for line in (P / folder / 'attempts/attempts.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['command'] == command]
    found = []
    for r in rows:
        file = next((P / folder / 'attempts/motion').glob(f"{r.get('attempt', r.get('name', 'none'))}.npz"), None)
        if file is None:
            continue
        m = np.load(file)
        found.append(dict(look(np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float), r['target']), success=r['success']))
    if not found:
        print(folder, 'no motions matched', list(rows[0])[:30])
        continue
    for won in (True, False):
        own = [f for f in found if bool(f['success']) == won]
        print(folder, command, 'success' if won else 'failed', len(own), 'of', len(found), '| lifted', sum(f['lifted'] for f in own), '| s at the piece before a lift, 10/50/90%', np.percentile([f['near_s'] for f in own], [10, 50, 90]).round(1).tolist(), '| over 8 s', sum(f['near_s'] > 8 for f in own), '| shuts there', np.percentile([f['shuts'] for f in own], [10, 50, 90]).tolist())
rows = [json.loads(line) for line in open('why-hovers.jsonl')]
for setting in ('n2100,half,place,open', 'n2100,full,grasp,open', 'n2,half,place,open'):
    when = []
    for r in rows:
        if r['setting'] == setting and r['above'] < 25 and r['jaw'] > -.1:
            jaw = np.array(r['plan'])[:, 5]
            low = np.flatnonzero(jaw < jaw[0] - .1)
            when.append(low[0] / 30 if len(low) else 9)
    when = np.array(when)
    print(setting, 'at the piece', len(when), 'plans | shut within 0.5 s', int((when <= .5).sum()), '| later in the plan', int(((when > .5) & (when < 9)).sum()), '| not at all', int((when == 9).sum()), '| when, s', np.sort(when[when < 9]).round(2).tolist())
