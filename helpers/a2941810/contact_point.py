"""Where does the hand press when a piece goes the wrong way? Every stroke of the model's own pushes: at its beginning, how far the hand's point lies beside the line through the piece's middle to the goal, and where the hand then goes. Training piles, CPU.
The hand's point is the middle between the closed finger tips (push_panel.hand), not the contact itself: some mm of doubt.
usage: contact_point.py FOLDER ..."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import mitsuba as mi

mi.set_variant('metal_ad_rgb')  # The part library wants one; nothing is rendered.
from push_panel import W, hand
from so101.trajectory_data import load_trajectory
from so101.wrist_renderer import PartLibrary

P, library, strokes = Path(os.environ['LEGO_PLANNER']) / 'other-commands', PartLibrary(), []
for name in sys.argv[1:]:
    labels = {x['attempt']: x for x in json.loads((W / f'{name}-labels.json').read_text())}
    for r in map(json.loads, (P / name / 'attempts/attempts.jsonl').read_text().splitlines()):
        if r['command'] != 'push':
            continue
        where = next(d for d in (P / 'rl-starts-1/data', Path(os.environ['LEGO_ROOT']) / 'data') if (d / 'trajectories' / r['trajectory']).exists())
        hull = library.hull(load_trajectory(where / 'trajectories' / r['trajectory']).parts[r['target']])
        with np.load(P / name / 'attempts/motion' / f"{r['attempt']}.npz", allow_pickle=True) as m:
            pose, joints, times = m['body_poses_xyz_wxyz'][:, r['target']].astype(float), m['joint_positions_rad'], m['time_s'].astype(float)
        turn = Rotation.from_quat(np.roll(pose[:, 3:], -1, axis=1))
        middle, goal = (pose[:, :3] + turn.apply((hull.min(0) + hull.max(0)) / 2)), np.asarray(r['goal'], float)[:2]
        hands, off = np.array([hand(j) for j in joints]), 1000 * np.linalg.norm(middle[:, :2] - goal, axis=1)
        moving = np.linalg.norm(middle[5:, :2] - middle[:-5, :2], axis=1) > .0015  # 9 mm/s over a sixth of a second.
        edges, joined = np.flatnonzero(np.diff(np.r_[0, moving.astype(int), 0])).reshape(-1, 2), []
        for a, b in edges:
            if joined and a - joined[-1][1] < 10:
                joined[-1][1] = b
            else:
                joined.append([a, b])
        for a, b in joined:
            b = min(b + 4, len(middle) - 1)
            way = middle[b, :2] - middle[a, :2]
            if np.linalg.norm(way) < .005 or off[a] < 5 or off[a] > 400:
                continue
            line = (goal - middle[a, :2]) / np.linalg.norm(goal - middle[a, :2])
            side = np.array([-line[1], line[0]])
            at = hands[a, :2] - middle[a, :2]
            half = float(np.abs((turn[a].apply(hull - (hull.min(0) + hull.max(0)) / 2))[:, :2] @ side).max())
            went = hands[b, :2] - hands[a, :2]
            angle = lambda v: abs(np.degrees(np.arctan2(v @ side, v @ line)))
            strokes.append(dict(attempt=r['attempt'], won=bool(r['success']), label=labels.get(r['attempt'], {}).get('label', 'won'), beside=1000 * abs(float(at @ side)), signed=1000 * float(at @ side), share=1000 * abs(float(at @ side)) / (1000 * half), half=1000 * half, behind=-1000 * float(at @ line), high=1000 * float(hands[a, 2] + .003), hand_angle=angle(went), piece_angle=angle(way), moved=1000 * float(np.linalg.norm(way)),
                                gained=float(off[a] - off[b]), turned=float(np.degrees((turn[b] * turn[a].inv()).magnitude())), drift=1000 * float(way @ side), off=float(off[a])))
good = [s for s in strokes if s['gained'] >= .7 * s['moved']]
bad = [s for s in strokes if s['gained'] < 0]
groups = {'strokes toward the goal': good, 'strokes that made it worse': bad, 'first: of won pushes, all': [s for s in strokes if s['won']], 'of "pushed aside/past", all': [s for s in strokes if s['label'].startswith('pushed')], 'of those, the worse strokes': [s for s in bad if s['label'].startswith('pushed')], 'near the goal (under 30 mm), toward': [s for s in good if s['off'] < 30], 'near the goal, worse': [s for s in bad if s['off'] < 30]}
print(len(strokes), 'strokes of', len({s['attempt'] for s in strokes}), 'pushes in', sys.argv[1:])
for what, own in groups.items():
    if own:
        q = lambda key: ' / '.join(f'{v:.0f}' for v in np.percentile([s[key] for s in own], (25, 50, 75)))
        print(f"{what:36s} {len(own):4d} | hand beside the line, mm {q('beside')} | as share of the half width {np.median([s['share'] for s in own]):.2f} | behind the middle, mm {q('behind')} | hand in front of the middle {np.mean([s['behind'] < 0 for s in own]):.0%} | hand's way off the line, degrees {q('hand_angle')} | piece's {q('piece_angle')} | piece turned {q('turned')}")
print('worse strokes by what the hand did: hand itself went over 60 degrees off', f"{np.mean([s['hand_angle'] > 60 for s in bad]):.0%}", '| hand went right (under 30) but the piece did not', f"{np.mean([s['hand_angle'] < 30 for s in bad]):.0%}", '| hand began beyond the middle, on the goal side', f"{np.mean([s['behind'] < 0 for s in bad]):.0%}")
print('does the piece turn off to the side away from the hand? correlation of the hand beside the line with the drift of the piece', np.corrcoef([s['signed'] for s in strokes if s['hand_angle'] < 45], [s['drift'] / s['moved'] for s in strokes if s['hand_angle'] < 45])[0, 1].round(2))
for low, high in ((0, 3), (3, 6), (6, 10), (10, 99)):
    own = [s for s in strokes if low <= s['beside'] < high and s['behind'] > 0]
    if own:
        print(f'hand behind the piece, {low}-{high} mm beside the line: {len(own)} strokes, toward the goal {np.mean([s["gained"] >= .7 * s["moved"] for s in own]):.0%}, worse {np.mean([s["gained"] < 0 for s in own]):.0%}')
