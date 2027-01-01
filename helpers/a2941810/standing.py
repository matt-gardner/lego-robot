"""What a standing hand is taught to do first: hand movement in the label's first 0.5 s, by training source. CPU. usage: standing.py"""
import json, os, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory
D, C, rng = Path(os.environ['LEGO_ROOT']) / 'data', Path('/Users/matt/data/dockyard/lego-planner-takeover/corrections'), np.random.default_rng(0)


def rows_of(t, ticks):
    robot, asked, got = robot_of(t), t['requested_joint_targets_rad'], t['tick_joint_positions_rad']; out = []
    for k in ticks:
        if k < 60 or k + 840 >= len(asked): continue
        # Like the model's input: three frames (0.1 s) back.
        still = np.degrees(np.abs(got[k] - got[k - 50])[:5]).max() < .3
        zero = robot.hand(asked[k]); path = np.array([robot.hand(asked[k + 16 * s]) for s in range(1, 51)]); far = np.linalg.norm(path - zero, axis=1) * 1e3
        turn = np.degrees(np.abs(asked[k + 233] - asked[k])[:5]).max(); jaw = abs(np.degrees(asked[k + 233][5] - asked[k][5]))
        out.append((t.command['phrase'], still, far[14], far[-1], turn, jaw))
    return out


def report(name, folders, decision, most=500):
    folders = [folders[i] for i in rng.permutation(len(folders))[:most]]; rows, bad = [], 0
    for f in folders:
        try:
            t = load_trajectory(f, piles=D / 'piles', robots=D / 'robot'); n = len(t['requested_joint_targets_rad'])
            rows += rows_of(t, [t.doc['correction']['decision_tick']] if decision else rng.integers(250, max(n - 860, 251), 4))
        except Exception as e:
            bad += 1; bad < 3 and print(f, repr(e)[:150])
    for command in ('grasp', 'place', 'push', 'view'):
        own = [r for r in rows if r[0] == command]
        if len(own) < 20: continue
        s = np.array([r[2:] for r in own if r[1]]); m = np.array([r[2:] for r in own if not r[1]])
        if not len(s): continue
        quiet = (s[:, 0] < 3) & (s[:, 2] < 2) & (s[:, 3] < 3); later = quiet & (s[:, 1] > 10)
        print(f'{name:34} {command:5} {len(own):4} windows, standing {len(s) / len(own):4.0%} | of the standing: nothing happens in the first 0.5 s {quiet.mean():4.0%}, and yet the hand goes >10 mm by 1.7 s {later.mean():4.0%} | median movement in 0.5 s, standing {np.median(s[:, 0]):5.1f} mm' + (f', moving {np.median(m[:, 0]):5.1f}' if len(m) else ''))


view = SftView(D / 'sft/revisions' / current(D / 'sft')).report; held = {view['segments'][k]['trajectory'] for k in view['validation_segments']}
spans = [D / 'trajectories' / r['trajectory'] for r in view['recordings'].values() if r['trajectory'] not in held]
report('ordinary, any moment', spans, False, 700)
report('round one, at the decision', sorted(f.parent for f in (D / 'corrections/round-1/trajectories').glob('pile_*/*/trajectory.json')), True, 1500)
for s in ('grasp-attempts-remade-final2-20261225', 'grasp-same-state-remade-final2-20261225', 'grasp-same-state-new-piles-final-20261225', 'grasp-close-now-final2-20261225', 'grasp-near-20261225', 'grasp-attempts-4-20261225'):
    report('round two: ' + s[:22], sorted(f.parent for f in (C / s / 'trajectories').glob('pile_*/*/trajectory.json')), True, 400)
