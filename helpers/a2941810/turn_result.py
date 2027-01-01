"""What turn.py found, with every fitting grasp counted. CPU. usage: turn_result.py"""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import sys
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
between = lambda a, b: abs((a - b + math.pi / 2) % math.pi - math.pi / 2)  # Two jaws: a half turn is the same.
_t = load_trajectory(ROOT / 'data/trajectories' / json.loads((W / 'score/windows.json').read_text())[0]['trajectory']); robot, limits = robot_of(_t), np.asarray(_t.joint_limits)
kept = pickle.loads((W / 'turn/rendered.pkl').read_bytes()); found = {n: np.load(W / f'turn/{n}.npz') for n in ('k', 's1000') if (W / f'turn/{n}.npz').exists()}
ways = {(r['view'], r['key']): r for f in ('ways-eval.json', 'ways-train.json') for r in json.loads((W / f).read_text()) if 'error' not in r}
def way(q):  # As in lie_ways.py, checked there against 21f1f7ff's directions.
    R = robot.frames(np.clip(decode_joints(np.asarray(q, float), limits), limits[:, 0], limits[:, 1]))[4][1]; return np.arctan2(R[1, 0], R[0, 0])
off = lambda w, ws: math.degrees(min(between(w, x) for x in ws))
rows = []
for i, key in enumerate(kept['eval']['keys']):
    r = ways.get(tuple(key))
    if not r or not r['ways']: continue
    rows.append(dict(i=i, view=key[0], **{k: r.get(k) for k in ('pile', 'way', 'ways', 'left', 'piece', 'mm', 'end_ok', 'close_s', 'height_mm', 'centre_mm')}))
chance = lambda r: np.mean([off(a, r['ways']) < 15 for a in np.linspace(0, math.pi, 60, endpoint=False)])
print(len(rows), 'states with a fitting grasp on', len({r['pile'] for r in rows}), 'piles; recording/planner itself turned within 15 deg when it closes:', np.mean([r['end_ok'] < 15 for r in rows if r['end_ok'] is not None]).round(2))


def over(v, p):
    by = defaultdict(list); [by[a].append(b) for a, b in zip(p, v)]; k = list(by); d = [np.mean(np.concatenate([by[k[j]] for j in rng.integers(len(k), size=len(k))])) for _ in range(1000)]
    return f'{np.mean(v):5.2f} [{np.percentile(d, 2.5):.2f} {np.percentile(d, 97.5):.2f}]'


must = [r for r in rows if 15 <= r['left'] <= 90 and r['close_s'] is not None and r['close_s'] < 6]
groups = [('all with 15-90 deg to turn', must), *[(v, [r for r in must if r['view'] == v]) for v in ('ordinary', 'eval', 'turneval')], ('closes within 1.7 s in the plan', [r for r in must if r['close_s'] <= 1.7]), ('long pieces (>2:1)', [r for r in must if r['piece'][0] > 2 * r['piece'][1]]), ('near-square (<1.3:1)', [r for r in must if r['piece'][0] < 1.3 * r['piece'][1]])]
for title, own in groups:
    if len(own) < 8: continue
    p = [r['pile'] for r in own]; print(f'\n{title}: {len(own)} states, {len(set(p))} piles; left now {np.median([r["left"] for r in own]):.0f} deg; chance to be within 15: {np.mean([chance(r) for r in own]):.2f}')
    plans = [('planner', lambda r: found['s1000']['eval_wanted'][r['i']])] + [(f'{n} {k[10:]}', lambda r, n=n, k=k: found[n][k][r['i']]) for n in found for k in found[n].files if k.startswith('eval_plan_')]
    for name, get in plans:
        a, b = [way(get(r)[14]) for r in own], [way(get(r)[49]) for r in own]; e0, e1 = [off(x, r['ways']) for x, r in zip(a, own)], [off(x, r['ways']) for x, r in zip(b, own)]
        gone = [r['left'] - e for r, e in zip(own, e1)]; moved = [math.degrees(between(x, r['way'])) for x, r in zip(b, own)]
        print(f'   {name:14} degrees gained after 0.5 s {np.mean([r["left"] - e for r, e in zip(own, e0)]):+5.1f}, after 1.7 s {over(gone, p)} | share right (<15) after 1.7 s {np.mean(np.array(e1) < 15):.2f} | hand turns at all, median {np.median(moved):.0f} deg')
for n in found:
    base = found[n]['eval_plan_own0']; 
    for k in found[n].files:
        if k.startswith('eval_plan_') and k != 'eval_plan_own0':
            idx = [r['i'] for r in must]; d = np.abs(found[n][k][idx] - base[idx])[:, 49]; w = [math.degrees(between(way(found[n][k][i][49]), way(base[i][49]))) for i in idx]; h = [np.linalg.norm(robot.hand(decode_joints(found[n][k][i][49].astype(float), limits)) - robot.hand(decode_joints(base[i][49].astype(float), limits))) * 1e3 for i in idx]
            print(f'{n}: plan with {k[10:]} against own0: turn differs by {np.median(w):.1f} deg (median), {np.percentile(w, 90):.1f} (90%); hand place by {np.median(h):.0f} mm; wrist roll joint {np.median(d[:, 4]):.1f} deg')

# ------------------------------- can the turn be read off
def clear(r):
    """The nearest way is clearly the nearest: any other direction (over 20 deg away from it) is at least 20 deg farther to turn. Otherwise the sign is arbitrary."""
    best = min(r['ways'], key=lambda w: between(w, r['way'])); rest = [math.degrees(between(w, r['way'])) for w in r['ways'] if math.degrees(between(w, best)) > 20]
    return r['left'] < 70 and (not rest or min(rest) >= r['left'] + 20)


meta = {'train': [ways.get(tuple(k)) for k in kept['train']['keys']], 'eval': [ways.get(tuple(k)) for k in kept['eval']['keys']]}
use = {p: np.array([bool(r) and r['left'] is not None and r['mm'] < 200 and clear(r) for r in meta[p]]) for p in meta}
print('\nused for reading off: clear nearest way', {p: f'{u.sum()} of {len(u)}' for p, u in use.items()})


def signed(r):
    best = min(r['ways'], key=lambda w: between(w, r['way'])); return best - r['way']


Y = {p: np.array([[math.cos(2 * signed(r)), math.sin(2 * signed(r))] for r, u in zip(meta[p], use[p]) if u]) for p in meta}
L = {p: np.array([r['left'] for r, u in zip(meta[p], use[p]) if u]) for p in meta}; G = {p: np.array([r['pile'] for r, u in zip(meta[p], use[p]) if u]) for p in meta}
E = [r for r, u in zip(meta['eval'], use['eval']) if u]


def given(p, cols):
    out = []
    for s, u in zip(kept[p]['samples'], use[p]):
        if u:
            k = [r == 'object' for r in s['roles']].index(True); out.append(np.r_[s['entity_box'][k].numpy(), s['history_state'].numpy()[-1]][cols])
    return np.array(out)


def regress(a, b, name):
    a, b = a.astype(np.float64), b.astype(np.float64); m, s = a.mean(0), a.std(0) + 1e-6; a, b = (a - m) / s, (b - m) / s
    if a.shape[1] > 1500: u = np.linalg.svd(a, full_matrices=False)[2][:400]; a, b = a @ u.T, b @ u.T; s = a.std(0) + 1e-6; a, b = a / s.max(), b / s.max()
    q, best = Y['train'].mean(0), None; names = sorted(set(G['train'])); fold = {g: i % 5 for i, g in enumerate(rng.permutation(names))}; f = np.array([fold[g] for g in G['train']])
    D = ((a ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None] - 2 * a @ a.T) / a.shape[1]; Db = ((b ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None] - 2 * b @ a.T) / a.shape[1]; scale = np.median(D)
    for width in (.1, .3, 1, 3):
        K = np.exp(-D / (width * scale))
        for lam in (1e-3, 1e-2, 1e-1, 1, 10):
            e = 0.
            for i in range(5):
                tr, te = f != i, f == i; e += ((K[np.ix_(te, tr)] @ np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(tr.sum()), Y['train'][tr] - q) + q - Y['train'][te]) ** 2).sum()
            if best is None or e < best[0]: best = e, width, lam
    _, width, lam = best; g = np.exp(-Db / (width * scale)) @ np.linalg.solve(np.exp(-D / (width * scale)) + lam * np.eye(len(a)), Y['train'] - q) + q
    turn = np.arctan2(g[:, 1], g[:, 0]) / 2; err = np.array([off(r['way'] + t, r['ways']) for r, t in zip(E, turn)]); must = L['eval'] >= 15
    cv = 1 - best[0] / ((Y['train'] - q) ** 2).sum(); r2 = 1 - ((g - Y['eval']) ** 2).sum() / ((Y['eval'] - Y['eval'].mean(0)) ** 2).sum()
    print(f"   {name:36} explained {r2:+.2f} (within training piles {cv:+.2f}) | where 15+ deg are left ({must.sum()}): right within 15 after the read turn {np.mean(err[must] < 15):.2f}, {over(err[must] < 15, G['eval'][must]).split('[')[1]} long pieces {np.mean((err < 15)[must & np.array([r['piece'][0] > 2 * r['piece'][1] for r in E])]):.2f}, median left {np.median(err[must]):.0f} deg")


print(f"\nCAN THE TURN BE READ OFF: fitted on {len(Y['train'])}, tested on {len(Y['eval'])}; chance {np.mean([chance(r) for r, l in zip(E, L['eval']) if l >= 15]):.2f}")
regress(given('train', slice(9, 15)), given('eval', slice(9, 15)), 'joints alone'); regress(given('train', slice(0, 9)), given('eval', slice(0, 9)), 'box alone'); regress(given('train', slice(0, 15)), given('eval', slice(0, 15)), 'box + joints')
for n in found:
    for key in ('object', 'action', 'late'):
        regress(found[n][f'train_{key}'][use['train']], found[n][f'eval_{key}'][use['eval']], f'{n}: ' + dict(object='piece token', action='action part, first 0.5 s', late='action part, last 0.5 s')[key])
    a, b = found[n]['train_image'][use['train']].astype(np.float32), found[n]['eval_image'][use['eval']].astype(np.float32)
    regress(a.mean(1), b.mean(1), f'{n}: image tokens averaged')
    m = a.reshape(-1, a.shape[-1])[:: 7]; m = m - m.mean(0); u = np.linalg.eigh(m.T @ m)[1][:, -24:]; regress((a @ u).reshape(len(a), -1), (b @ u).reshape(len(b), -1), f'{n}: image tokens with their place')
px = []
for r, s in zip(E, [s for s, u in zip(kept['eval']['samples'], use['eval']) if u]):
    k = [q == 'object' for q in s['roles']].index(True); b = s['entity_box'][k].numpy(); el = math.hypot(b[3], b[4]); px.append((400 * (b[2] + el), 400 * (b[2] - el), r['height_mm']))
px = np.array(px); print('\nPIECE IN THE PICTURE (320x240): long side, short side in pixels, 10/50/90%:', np.percentile(px[:, 0], (10, 50, 90)).round(0), np.percentile(px[:, 1], (10, 50, 90)).round(0), '; one image token covers 40x40 pixels, one raw patch 10x10')
