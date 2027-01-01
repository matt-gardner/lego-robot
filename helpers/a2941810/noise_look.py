"""Reads what noise_draws.py found. CPU. usage: noise_look.py [FOLDER]   FOLDER/states.json says which states."""
from collections import defaultdict
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0); D = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'draws'
S = json.loads((D / 'states.json').read_text()); F = {n: dict(np.load(D / f'{n}.npz')) for n in ('k', 's1000') if (D / f'{n}.npz').exists()}
turn = pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']['keys']; ways = {(r['view'], r['key']): r for r in json.loads((W / 'ways-eval.json').read_text())}
rowsof = {s: pickle.loads((W / s / 'rendered.pkl').read_bytes())[s]['rows'] for s in ('close', 'closemore')}
t = load_trajectory(ROOT / 'data/trajectories' / json.loads((W / 'score/windows.json').read_text())[0]['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits)
J = lambda q: np.clip(decode_joints(np.asarray(q, float), l), l[:, 0], l[:, 1]); hand = lambda q: robot.hand(J(q)) * 1e3
def lie(q): R = robot.frames(J(q))[4][1]; return np.arctan2(R[1, 0], R[0, 0])
apart = lambda a, b: np.degrees(abs((a - b + np.pi / 2) % np.pi - np.pi / 2)); K = (14, 49); T = ('0.5 s', '1.7 s')
info = []
for kind, i in S:
    r = ways.get(tuple(turn[i])) if kind == 'grasp' else None
    info.append(dict(kind=kind, pile=r['pile'] if r else turn[i][1].split('-')[0] if kind == 'grasp' else rowsof[kind][i]['recording'].split('-')[0], r=r))
piles = np.array([x['pile'] for x in info]); near = np.array([x['kind'] == 'grasp' and turn[i][0] == 'eval' for x, (_, i) in zip(info, S)]); grasp = np.array([x['kind'] == 'grasp' for x in info])
H = {n: {k: np.array([[hand(q[j]) for j in K] for q in v]) for k, v in f.items() if k != 'some'} for n, f in F.items()}


def cut(a, b, p):
    """How much smaller the mean of b is than that of a; range over piles."""
    by = defaultdict(list); [by[x].append(j) for j, x in enumerate(p)]; keys = list(by); v = []
    for _ in range(500): i = np.concatenate([by[keys[j]] for j in rng.integers(len(keys), size=len(keys))]); v.append(1 - b[i].mean() / a[i].mean())
    return f'{1 - b.mean() / a.mean():+.0%} [{np.percentile(v, 2.5):+.0%} {np.percentile(v, 97.5):+.0%}]'


for title, own in (('NEAR GRASPS', near), ('GRASPS FURTHER OFF', grasp & ~near), ('CLOSE GOALS', ~grasp)):
    if not own.any(): continue
    print(f'\n{title}: {own.sum()} states, {len(set(piles[own]))} piles')
    for n, f in F.items():
        h = H[n]; w = h['wanted'][own]; start = np.array([hand(q[0]) for q in f['wanted'][own]]); P = np.stack([h[f'one:{d}'][own] for d in range(8)]); half = np.stack([h[f'half:{d}'][own] for d in range(4)])
        middle = lambda keys: np.array([[hand(q[j]) for j in K] for q in np.mean([f[k][own] for k in keys], 0)]); m8, hm = middle([f'one:{d}' for d in range(8)]), middle([f'half:{d}' for d in range(4)])
        e = lambda x: np.linalg.norm(x - w, axis=-1)
        for j, s in enumerate(T):
            pair = np.median([np.linalg.norm(P[a, :, j] - P[b, :, j], axis=1) for a in range(8) for b in range(a)]); one = e(P).mean(0)[:, j]
            go = lambda x: ((x - start[:, None])[:, j] * (w - start[:, None])[:, j]).sum() / ((w - start[:, None])[:, j] ** 2).sum()
            print(f"  {n:5} {s}: two draws apart {pair:5.1f} mm (half noise {np.median([np.linalg.norm(half[a, :, j] - half[b, :, j], axis=1) for a in range(4) for b in range(a)]):.1f}) | error: one draw {one.mean():.1f}, standing still {np.linalg.norm(w[:, j] - start, axis=1).mean():.1f}; cut by mean of 8 {cut(one, e(m8)[:, j], piles[own])}, zero noise {cut(one, e(h['zero:0'][own])[:, j], piles[own])}, half {cut(one, e(half).mean(0)[:, j], piles[own])}, mean of 4 half {cut(one, e(hm)[:, j], piles[own])} | share of the way: one {np.mean([go(p) for p in P]):+.2f}, mean {go(m8):+.2f}, zero {go(h['zero:0'][own]):+.2f}")

print('\nMORE OR FEWER SAMPLING STEPS, 3 same draws (used now: 10)')
for n, f in F.items():
    some = f['some']; some = some[some < len(S)]; w = H[n]['wanted'][some]
    for steps in ('steps5', 'one', 'steps40'):
        P = np.stack([H[n][f'{steps}:{d}'][some] if steps == 'one' else H[n][f'{steps}:{d}'] for d in range(3)]); ten = np.stack([H[n][f'one:{d}'][some] for d in range(3)])
        print(f'  {n:5} {steps:8}', ' | '.join(f"{s}: draws apart {np.median([np.linalg.norm(P[a, :, j] - P[b, :, j], axis=1) for a in range(3) for b in range(a)]):.1f} mm, error {np.linalg.norm(P[:, :, j] - w[:, j], axis=-1).mean():.1f}, away from 10 steps {np.median(np.linalg.norm(P[:, :, j] - ten[:, :, j], axis=-1)):.1f}" for j, s in enumerate(T)))

print("\nWHAT MOVES THE PLAN: another state's part put in, same noise; median mm the hand's place changes")
for n in F:
    for title, own in (('grasps', grasp), ('close goals', ~grasp)):
        print(f'  {n:5} {title:11}', ' | '.join(f"{s}: " + ', '.join(f"{k} {np.median(np.linalg.norm(H[n][k2][own][:, j] - H[n]['one:0'][own][:, j], axis=1)):.1f}" for k, k2 in (('picture', 'swap-image:0'), ('piece box', 'swap-piece:0'), ('arm and past', 'swap-arm:0'), ('another noise', 'one:1'))) for j, s in enumerate(T)))

two = []
for i, x in enumerate(info):
    r = x['r']
    if not r or not r['ways'] or r['left'] is None: continue
    best = min(r['ways'], key=lambda v: apart(v, r['way'])); o = [v for v in r['ways'] if apart(v, best) > 35]
    if o and r['left'] >= 10 and min(apart(v, r['way']) for v in o) - r['left'] < 15: two.append(i)
print(f'\nTWO COMPARABLE WAYS (over 35 deg apart, less than 15 deg difference in turn): {len(two)} grasps, {len(set(piles[two]))} piles; hand fits one of them (within 15 deg) after 1.7 s')
for n, f in F.items():
    fit = lambda q, i: min(apart(lie(q), v) for v in info[i]['r']['ways']) < 15
    a = np.array([[lie(f[f'one:{d}'][i][49]) for d in range(8)] for i in two]); spread = [np.median([apart(x[p], x[q]) for p in range(8) for q in range(p)]) for x in a]
    print(f"  {n:5} one draw {np.mean([fit(f[f'one:{d}'][i][49], i) for i in two for d in range(8)]):.2f}, mean of 8 {np.mean([fit(np.mean([f[f'one:{d}'][i] for d in range(8)], 0)[49], i) for i in two]):.2f}, zero noise {np.mean([fit(f['zero:0'][i][49], i) for i in two]):.2f}, planner {np.mean([fit(f['wanted'][i][49], i) for i in two]):.2f} | directions of two draws apart, median {np.median(spread):.0f} deg; over 35 deg in {np.mean(np.array(spread) > 35):.0%} of the states")

print('\nWHERE THE ACTION PART LOOKS (first 0.5 s of the plan, mean of layers)')
for n in F:
    L = pickle.loads((D / f'{n}-look.pkl').read_bytes()); G = L['groups']
    print(f'  {n}: tokens going in: ' + ', '.join(f"{g} {np.mean([x[0] for x in v]):.0f} of length {np.mean([x[1] for x in v]):.0f}, differs between states by {np.sqrt(np.var([x[2] for x in v], 0).sum()):.1f}" for g, v in L['tokens'].items()))
    layers = sorted({k[1] for k in L['sums']}); own = {'reads situation (cross)': [x for x in layers if x % 2], 'reads situation and plan (self)': [x for x in layers if not x % 2]}
    for step in (0, 9):
        for title, ls in own.items():
            share = np.mean([L['sums'][step, x][1] / L['sums'][step, x][0] for x in ls], 0); size = np.mean([(s := L['sums'][step, x])[4] / s[0] / (s[4] / s[0]).sum() for x in ls], 0)
            var = [(s := L['sums'][step, x])[3] / s[0] - (s[2] / s[0]) ** 2 for x in ls]; vary = np.mean([v.sum(1) / v.sum() for v in var], 0)
            print(f'    sampling step {step + 1:2}, {title:31}: attention ' + ' '.join(f'{g} {x:.0%}' for g, x in zip(G, share)) + ' | size of what it takes ' + ' '.join(f'{g} {x:.0%}' for g, x in zip(G, size)) + ' | part of the differences between states ' + ' '.join(f'{g} {x:.0%}' for g, x in zip(G, vary)))
