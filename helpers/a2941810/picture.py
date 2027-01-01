"""What does the picture do for the hand's place? CPU. usage: picture.py"""
from collections import defaultdict
import json, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
import os
W, rng = Path(__file__).parent, np.random.default_rng(0)
K = pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']; F = {n: np.load(W / f'turn/{n}.npz') for n in ('s1000', 'k') if (W / f'turn/{n}.npz').exists()}
win = json.loads((W / 'score/windows.json').read_text()); t = load_trajectory(Path(os.environ['LEGO_ROOT']) / 'data/trajectories' / win[0]['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits)
hand = lambda q: robot.hand(np.clip(decode_joints(np.asarray(q, float), l), l[:, 0], l[:, 1])) * 1e3
key = K['keys']; pile = np.array([(win[k[1]]['recording'] if k[0] == 'ordinary' else k[1]).split('-')[0] for k in key]); view = np.array([k[0] for k in key]); n = len(key); want = F['s1000']['eval_wanted']
A = {r: np.array([hand(want[i, r]) for i in range(n)]) for r in (0, 14, 49)}
for title, m in (('all grasps', np.ones(n, bool)), ('ordinary', view == 'ordinary'), ('near', view == 'eval'), ('same state', view == 'turneval')):
    print(f'\n{title}: {m.sum()} states; planner goes {np.median(np.linalg.norm(A[49] - A[0], axis=1)[m]):.0f} mm in 1.7 s (median)')
    for name, z in F.items():
        P = {k[10:]: {r: np.array([hand(z[k][i, r]) for i in range(n)]) for r in (14, 49)} for k in z.files if k.startswith('eval_plan_')}
        for k, p in P.items():
            e = np.linalg.norm(p[49] - A[49], axis=1); d = e - np.linalg.norm(P['own0'][49] - A[49], axis=1); by = defaultdict(list); [by[a].append(b) for a, b in zip(pile[m], d[m])]; g = list(by); v = [np.mean(np.concatenate([by[g[j]] for j in rng.integers(len(g), size=len(g))])) for _ in range(500)]
            w = A[49][m] - A[0][m]; share = ((p[49][m] - A[0][m]) * w).sum() / (w ** 2).sum()
            print(f'   {name:6}{k:6} place error at 1.7 s: median {np.median(e[m]):5.1f} mm, mean {e[m].mean():5.1f}; mean change against own0 {d[m].mean():+5.1f} [{np.percentile(v, 2.5):+.1f} {np.percentile(v, 97.5):+.1f}] | share of the way {share:.2f} | place differs from own0 by {np.median(np.linalg.norm(p[49] - P["own0"][49], axis=1)[m]):.0f} mm')
