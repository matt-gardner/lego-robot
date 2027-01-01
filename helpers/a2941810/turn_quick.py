"""Without the fitting grasps: how far does the wrist turn, and does picture or box change it? CPU. usage: turn_quick.py"""
from collections import defaultdict
import json
from pathlib import Path
import pickle
import numpy as np
W, rng = Path(__file__).parent, np.random.default_rng(0)
kept = pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']; found = {n: np.load(W / f'turn/{n}.npz') for n in ('k', 's1000') if (W / f'turn/{n}.npz').exists()}
want = found['s1000']['eval_wanted']; pile = np.array([str(k[1]).split('-')[0] if k[0] != 'ordinary' else 'o' + str(json.loads((W / 'score/windows.json').read_text())[k[1]]['recording']).split('-')[0] for k in kept['keys']]); view = np.array([k[0] for k in kept['keys']])
W1 = want[:, 49, 4] - want[:, 0, 4]; long = np.array([(lambda b: (b[2] + np.hypot(b[3], b[4])) / max(b[2] - np.hypot(b[3], b[4]), 1e-3))(s['entity_box'][[r == 'object' for r in s['roles']].index(True)].numpy()) for s in kept['samples']])
for title, m in (('all', np.abs(W1) > 15), ('ordinary windows', (np.abs(W1) > 15) & (view == 'ordinary')), ('near', (np.abs(W1) > 15) & (view == 'eval')), ('same state, from anywhere', (np.abs(W1) > 15) & (view == 'turneval')), ('long pieces >2:1 in the box', (np.abs(W1) > 15) & (long > 2)), ('near-square <1.4:1', (np.abs(W1) > 15) & (long < 1.4))):
    i = np.flatnonzero(m)
    if len(i) < 8: continue
    by = defaultdict(list); [by[pile[j]].append(j) for j in i]; keys = list(by); D = [np.concatenate([by[keys[a]] for a in rng.integers(len(keys), size=len(keys))]) for _ in range(500)]
    print(f'\n{title}: planner rolls the wrist by >15 deg in the plan: {len(i)} states, {len(keys)} piles, median {np.median(np.abs(W1[i])):.0f} deg; done after 0.5 s {(W1[i] * (want[i, 14, 4] - want[i, 0, 4])).sum() / (W1[i] ** 2).sum():.2f}')
    for n, z in found.items():
        for k in [k for k in z.files if k.startswith('eval_plan_')]:
            g = lambda ix, t: (W1[ix] * (z[k][ix, t, 4] - want[ix, 0, 4])).sum() / (W1[ix] ** 2).sum(); v = [g(d, 49) for d in D]
            print(f'   {n:6} {k[10:]:6} share of that turn after 0.5 s {g(i, 14):+.2f}, after 1.7 s {g(i, 49):+.2f} [{np.percentile(v, 2.5):+.2f} {np.percentile(v, 97.5):+.2f}] | rolls at all, median {np.median(np.abs(z[k][i, 49, 4] - want[i, 0, 4])):.0f} deg | right side {np.mean(np.sign(z[k][i, 49, 4] - want[i, 0, 4]) == np.sign(W1[i])):.2f}')
for n, z in found.items():
    for k in [k for k in z.files if k.startswith('eval_plan_') and k != 'eval_plan_own0']:
        d = np.abs(z[k][:, 49] - z['eval_plan_own0'][:, 49]); print(n, k[10:], 'against own0, plan end, median joint difference deg (pan lift elbow wrist roll):', np.median(d[:, :5], 0).round(1), '90%:', np.percentile(d[:, :5], 90, 0).round(1))
