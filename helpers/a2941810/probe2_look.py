"""Stop rules and turn measures for the probes; k and s1000 from last night's files, same draws. CPU. usage: probe2_look.py [NAME...]"""
from collections import defaultdict
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT']); names = ['k', 's1000', *sys.argv[1:]]
def old(n):
    out = {}
    for p, f, q in (('near', 'near', 'eval'), ('close', 'close', 'close'), ('closemore', 'closemore', 'closemore')):
        z = np.load(W / f / f'{n}.npz'); out |= {f'{p}:{d}': z[f'{q}_plans'][d] for d in range(4)} | {f'{p}:want': z[f'{q}_wanted']}
    z = np.load(W / f'turn/{n}.npz'); out |= {'turn:want': z['eval_wanted']} | {f'turn:{b}': z[f'eval_plan_{a}'] for a, b in (('own0', 0), ('own1', 1), ('box0', 'box')) if f'eval_plan_{a}' in z.files}; return out
Z = {n: dict(np.load(W / f'probe2/{n}.npz')) if (W / f'probe2/{n}.npz').exists() else old(n) for n in names}; rng = np.random.default_rng(0)
def boot(f, piles):
    by = defaultdict(list); [by[p].append(i) for i, p in enumerate(piles)]; k = list(by); return [f(np.concatenate([by[k[j]] for j in rng.integers(len(k), size=len(k))])) for _ in range(1000)]
def show(f, piles, n0='s1000'):
    """f(name, index). Ranges over piles, and of the change against s1000 on the same states."""
    own = np.arange(len(piles)); r = {}
    for n in names:
        v = boot(lambda i: f(n, i), piles); d = boot(lambda i: f(n, i) - f(n0, i), piles) if n != n0 else None; print(f"    {n:8} {f(n, own):+.2f} [{np.percentile(v, 2.5):+.2f} {np.percentile(v, 97.5):+.2f}]" + (f"  against s1000 {f(n, own) - f(n0, own):+.2f} [{np.percentile(d, 2.5):+.2f} {np.percentile(d, 97.5):+.2f}]" if d else ''))
rows = pickle.loads((W / 'near/rendered.pkl').read_bytes())['eval']['rows']; T = [load_trajectory(W / 'near-eval/trajectories' / r['trajectory']) for r in rows]
def hands(t, plans, k): r, l = robot_of(t), np.asarray(t.joint_limits); return np.array([r.hand(np.clip(decode_joints(np.asarray(p[k], float), l), l[:, 0], l[:, 1])) * 1e3 for p in plans])
V = {n: [np.stack([hands(t, [Z[n][f'near:{d}'][i] for d in range(4)], k).mean(0) for k in (14, 49)]) - hands(t, [Z['s1000']['near:want'][i]], 0)[0] for i, t in enumerate(T)] for n in names}; V['planner'] = [np.stack([hands(t, [Z['s1000']['near:want'][i]], k)[0] for k in (14, 49)]) - hands(t, [Z['s1000']['near:want'][i]], 0)[0] for i, t in enumerate(T)]
need = np.array([v[1] for v in V['planner']]); size = np.linalg.norm(need, axis=1); own = np.flatnonzero((size >= 3) & (size < 40)); pile = np.array([t.doc['pile_id'] for t in T])[own]
g = lambda n, i: (np.array([V[n][j][0] for j in own[i]]) * need[own[i]]).sum() / (need[own[i]] ** 2).sum()
print(f"NEAR GRASPS, {len(own)} states, {len(set(pile))} piles, share of the planner's way after 0.5 s; planner {g('planner', np.arange(len(own))):.2f}. Go on from 0.20"); show(g, pile)
C, P = [], []
for s in ('close', 'closemore'):
    for i, r in enumerate(pickle.loads((W / s / 'rendered.pkl').read_bytes())[s]['rows']):
        t = load_trajectory(W / f'near-{s}/trajectories' / r['trajectory']); e = t.doc['correction']; q = e['from_goal_mm']
        if q['goal'] == 'below' or 'let go' in str(e.get('kind')): continue
        goal = np.asarray(t.command['goal_xy']); u = goal / np.linalg.norm(goal); n0 = hands(t, [Z['s1000'][f'{s}:want'][i]], 0)[0]; C.append(dict(need=-(q['out'] * u + q['side'] * np.array([-u[1], u[0]])), planner=(hands(t, [Z['s1000'][f'{s}:want'][i]], 14)[0] - n0)[:2], **{n: (hands(t, [Z[n][f'{s}:{d}'][i] for d in range(4)], 14).mean(0) - n0)[:2] for n in names})); P.append(t.doc['pile_id'])
h = lambda n, i: sum(C[j][n] @ C[j]['need'] for j in i) / sum(C[j]['need'] @ C[j]['need'] for j in i)
print(f"CLOSE GOALS, sideways, {len(C)} states, {len(set(P))} piles, share after 0.5 s; planner {h('planner', range(len(C))):.2f}. Go on from 0.20"); show(h, P)
t0 = load_trajectory(ROOT / 'data/trajectories' / json.loads((W / 'score/windows.json').read_text())[0]['trajectory']); R0, L0 = robot_of(t0), np.asarray(t0.joint_limits)
def way(q): R = R0.frames(np.clip(decode_joints(np.asarray(q, float), L0), L0[:, 0], L0[:, 1]))[4][1]; return np.arctan2(R[1, 0], R[0, 0])
apart = lambda a, b: np.degrees(abs((a - b + np.pi / 2) % np.pi - np.pi / 2)); ways = {(r['view'], r['key']): r for r in json.loads((W / 'ways-eval.json').read_text())}
M = [(i, r) for i, key in enumerate(pickle.loads((W / 'turn/rendered.pkl').read_bytes())['eval']['keys']) if (r := ways.get(tuple(key))) and r['ways'] and (r['left'] or 0) >= 15]
A = {n: {i: [way(Z[n][f'turn:{d}'][i][49]) for d in (0, 1, 'box') if f'turn:{d}' in Z[n]] for i, _ in M} for n in names}; F = lambda n, i, r: np.mean([min(apart(a, w) for w in r['ways']) < 15 for a in A[n][i][:2]])
for title, test in (('all', lambda r: True), ('long (>2:1), within 100 mm', lambda r: r['piece'][0] > 2 * r['piece'][1] and r['mm'] < 100), ('middle, within 100 mm', lambda r: 1.3 < r['piece'][0] / r['piece'][1] <= 2 and r['mm'] < 100), ('near-square (<1.3:1), within 100 mm', lambda r: r['piece'][0] <= 1.3 * r['piece'][1] and r['mm'] < 100)):
    m = [x for x in M if test(x[1])]; p = [r['pile'] for _, r in m]; print(f"TURN, {title}: 15+ degrees to go, {len(m)} states, {len(set(p))} piles; hand fits after 1.7 s, mean of two draws; planner {np.mean([min(apart(way(Z['s1000']['turn:want'][i][49]), w) for w in r['ways']) < 15 for i, r in m]):.2f}, a random direction {np.mean([np.mean([min(apart(x, w) for w in r['ways']) < 15 for x in np.linspace(0, np.pi, 60, endpoint=False)]) for _, r in m]):.2f}"); show(lambda n, i: np.mean([F(n, *m[j]) for j in i]), p)
for n in names:
    if len(next(iter(A[n].values()))) > 2: print(f"OUTLINE TURNED 90 degrees, {n}: planned direction changes by {np.median([apart(a[0], a[2]) for a in A[n].values()]):.1f} degrees (middle)")
