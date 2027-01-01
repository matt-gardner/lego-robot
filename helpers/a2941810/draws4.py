"""One draw of the noise against the mean of four, from the plans saved last night. CPU. usage: draws4.py
Error = distance of the hand to the planner's hand at that moment (the recorded way), mm. Ranges over piles."""
from collections import defaultdict
import os
from pathlib import Path
import pickle
import sys
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, rng, ROWS = Path(__file__).parent, np.random.default_rng(0), (14, 49)
for title, sets in (('NEAR GRASPS', (('near', 'eval', 'near-eval'),)), ('CLOSE GOALS', (('close', 'close', 'near-close'), ('closemore', 'closemore', 'near-closemore')))):
    rows = []
    for folder, part, where in sets:
        kept = pickle.loads((W / folder / 'rendered.pkl').read_bytes())[part]['rows']; Z = {n: np.load(W / folder / f'{n}.npz') for n in ('k', 's1000')}
        Z = {n: (z[f'{part}_wanted'], z[f'{part}_plans']) for n, z in Z.items()}
        for i, row in enumerate(kept):
            t = load_trajectory(W / where / 'trajectories' / row['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits)
            J = lambda c: np.clip(decode_joints(np.asarray(c, float), l), l[:, 0], l[:, 1]); H = lambda q: np.array([robot.hand(q[k]) * 1e3 for k in ROWS])
            want = J(Z['k'][0][i]); w = H(want); r = dict(pile=t.doc['pile_id'], way=np.linalg.norm(w - robot.hand(want[0]) * 1e3, axis=1))
            for n in Z:
                q = np.array([J(p[i]) for p in Z[n][1]]); P = np.array([H(x) for x in q]); mean = H(q.mean(0))
                r[n] = dict(one=np.linalg.norm(P - w, axis=2).mean(0), mean4=np.linalg.norm(mean - w, axis=1), spread=np.array([[np.linalg.norm(P[a, k] - P[b, k]) for a in range(4) for b in range(a)] for k in range(2)]).mean(1),
                            jaw_spread=np.degrees(q[:, 14, 5].std(0, ddof=1)))
            rows.append(r)
    by = defaultdict(list); [by[r['pile']].append(r) for r in rows]; keys = list(by); D = [[r for j in rng.integers(len(keys), size=len(keys)) for r in by[keys[j]]] for _ in range(500)]
    print(title, len(rows), 'states,', len(keys), 'piles; planner way 0.5/1.7 s, median', np.median([r['way'] for r in rows], 0).round(1), '; standing still would miss by', np.mean([r['way'] for r in rows], 0).round(1))
    for n in ('k', 's1000'):
        for t, s in enumerate(('0.5 s', '1.7 s')):
            f = lambda R: 1 - np.mean([r[n]['mean4'][t] for r in R]) / np.mean([r[n]['one'][t] for r in R])
            print(f"  {n:5} {s}: two draws apart, median {np.median([r[n]['spread'][t] for r in rows]):5.1f} mm | error one draw {np.mean([r[n]['one'][t] for r in rows]):5.1f}, mean of 4 {np.mean([r[n]['mean4'][t] for r in rows]):5.1f}; cut {f(rows):.0%} [{np.percentile(v := [f(d) for d in D], 2.5):.0%} {np.percentile(v, 97.5):.0%}]")
