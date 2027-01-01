"""From the comparison of i2/j/k (4 attempts per start): how much does a later start help the same recording, and can the scene predict success?"""
import json, numpy as np
from collections import defaultdict
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import expit
from so101.trajectory_data import load_trajectory
import os; D = Path(os.environ['LEGO_ROOT']); W = Path(__file__).parent; d = json.loads((W/'compare_weights.json').read_text())
rows = []
for weights, found in d['found'].items():
    by = defaultdict(list)
    for start, ok in found['each'].values():
        if ok is not None: by[start].append(bool(ok))
    for start, ys in by.items():
        kind = d['kind'][start]; rec = start.removesuffix('-10mm').removesuffix('-20mm').rsplit('-', 1)[0]
        rows.append((weights, rec, 4.5 if 'whole' in kind else 1.5 if '1.5' in kind else 2.5, 10 * ('10 mm' in kind) + 20 * ('20 mm' in kind), sum(ys), len(ys)))
recs = sorted({r[1] for r in rows}); ws = sorted({r[0] for r in rows}); k = np.array([r[4] for r in rows]); n = np.array([r[5] for r in rows])
late, off = np.array([r[2] for r in rows]), np.array([r[3] for r in rows]); ri = np.array([recs.index(r[1]) for r in rows]); wi = np.array([ws.index(r[0]) for r in rows])
print(len(rows), 'starts x weights,', len(recs), 'recordings; mixed among 4:', round(np.mean((k > 0) & (k < n)), 2))
def fit(X, ridge):
    f = lambda b: -(k * np.log(expit(X @ b) + 1e-12) + (n - k) * np.log(expit(-X @ b) + 1e-12)).sum() + (ridge * b ** 2).sum()
    return minimize(f, np.zeros(X.shape[1])).x
for name, keep in (('1.5 to 2.5 s', (late < 4) & (off == 0)), ('all', np.ones(len(k), bool))):
    s = keep; X = np.c_[np.eye(len(recs))[ri], np.eye(len(ws))[wi], late, off / 10][s]; kk, nn = k, n; k, n = k[s], n[s]
    b = fit(X, np.r_[np.full(len(recs), .125), np.full(len(ws), .01), 0., 0.]); print(name, 'success logit per second earlier', round(b[-2], 2), 'per 10 mm beside', round(b[-1], 2)); k, n = kk, nn

view = json.loads(max((D/'data/sft/revisions').glob('*/collection.json'), key=lambda p: p.stat().st_mtime).read_bytes())['recordings']
def scene(rec):
    t = load_trajectory(D/'data/trajectories'/view[rec]['trajectory']); i = t.command['target_index']; P = t['body_poses_xyz_wxyz'][0][:, :3]; q = P[i]; r = np.linalg.norm(P[:, :2] - q[:2], axis=1)
    return [len(t.parts), ((r < .03) & (P[:, 2] > q[2] + .004)).sum(), (r < .05).sum(), np.hypot(*q[:2]), q[2] * 100]
F = np.array([scene(r) for r in recs], float); F = (F - F.mean(0)) / (F.std(0) + 1e-9); B = np.c_[np.eye(len(ws))[wi], late, late > 4, off / 10]
kk, nn = k, n
def held(X):
    p = np.zeros(len(kk))
    for r in range(len(recs)):
        global k, n
        t = ri != r; k, n = kk[t], nn[t]; p[~t] = expit(X[~t] @ fit(X[t], 1.))
    k, n = kk, nn; return p
ll = lambda p: (kk * np.log(p) + (nn - kk) * np.log(1 - p)).sum() / nn.sum()
base, full = held(B), held(np.c_[B, F[ri]])
print('log-likelihood per attempt on recordings left out: start only', round(ll(base), 3), ', with scene', round(ll(full), 3), ', constant', round(ll(np.full(len(kk), kk.sum() / nn.sum())), 3), ', own rate (limit)', round(ll(np.clip(kk / nn, .02, .98)), 3))
for name, p in (('start only', base), ('with scene', full)):
    s = off < 99; mid = (p > .3) & (p < .7); m = (kk > 0) & (kk < nn); print(name, '| predicted 30-70%:', mid.sum(), 'starts, mixed', round(m[mid].mean(), 2), '| others', (~mid).sum(), 'mixed', round(m[~mid].mean(), 2))
