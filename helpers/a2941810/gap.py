"""How far the last applied target is from the measured arm, at the policy's decisions and in training recordings. CPU, little memory."""
import json, numpy as np, follow_box as f
from collections import defaultdict
from pathlib import Path
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory
from so101.off_path import robot_of
P = Path('/Users/matt/data/dockyard/lego-planner-takeover'); rows = []
def add(kind, t, g, i, q, before, applied, **more):
    step = np.linalg.norm(g.hand(q) - g.hand(before)) * 1e3 * 30 / 3; a = np.clip(applied, np.array(t.joint_limits)[:, 0], np.array(t.joint_limits)[:, 1])
    rows.append(dict(kind=kind, command=t.command['phrase'], gap=float(np.linalg.norm(g.hand(a) - g.hand(q)) * 1e3), joints=np.degrees(a - q).tolist(), speed=float(step), **more))
for folder in ('attempts', 'attempts-2'):
    for x in map(json.loads, (P/folder/'attempts.jsonl').read_text().splitlines()):
        t = load_trajectory(f.D/'data/trajectories'/x['trajectory']); g = robot_of(t); m, d = np.load(P/folder/'motion'/f"{x['attempt']}.npz"), np.load(P/folder/'decisions'/f"{x['attempt']}.npz"); T, Q = m['time_s'], m['joint_positions_rad']
        for n, at in enumerate(d['time_s']):
            i = int(abs(T - at).argmin())
            if i >= 3: add('policy', t, g, i, Q[i], Q[i - 3], d['applied_before_rad'][n], n=n, success=bool(x['success']), attempt=folder + x['attempt'])
r = SftView(f.D/'data/sft/revisions'/current(f.D/'data/sft')).report; rng = np.random.default_rng(0); by = defaultdict(list)
held = {r['segments'][k]['trajectory'] for k in r['validation_segments']}
for v in r['recordings'].values():
    if v['trajectory'] not in held: by[v['command']].append(v['trajectory'])
for c, names in by.items():
    for name in rng.permutation(sorted(names))[:60]:
        t = load_trajectory(f.D/'data/trajectories'/name); g = robot_of(t); Q, A, k = t['joint_positions_rad'], t['applied_joint_targets_rad'], t.observation_ticks
        for i in range(20, len(k), 15): add('recording', t, g, i, Q[i], Q[i - 3], A[k[i] - 1])
(Path('gap.json')).write_text(json.dumps(rows)); pct = lambda v: ' '.join(f'{p:.1f}' for p in np.percentile(v, (50, 90, 99, 100)))
for kind in ('recording', 'policy'):
    for c in ('grasp', 'view', 'place', 'push'):
        s = [q for q in rows if q['kind'] == kind and q['command'] == c]; gap = np.array([q['gap'] for q in s]); v = np.array([q['speed'] for q in s]); print(f'{kind:9} {c:5} n {len(s):4} gap mm (50 90 99 max) {pct(gap)} | over 12 mm {np.mean(gap > 12):.0%}, of these slower than 10 mm/s {np.mean(v[gap > 12] < 10) if (gap > 12).any() else 0:.0%} | seconds of lag, median where moving {np.median((gap / v)[v > 30]) if (v > 30).any() else 0:.2f}')
for kind in ('recording', 'policy'):
    j = np.abs([q['joints'] for q in rows if q['kind'] == kind]); print(kind, 'joint gap deg: 50%', np.percentile(j, 50, 0).round(1), '99%', np.percentile(j, 99, 0).round(1), 'max', j.max(0).round(1))
s = [q for q in rows if q['kind'] == 'policy']; print('by decision:', {n: (len(z), f"{np.mean([a > 12 for a in z]):.0%}", round(float(np.median(z)), 1), round(float(np.percentile(z, 90)), 1)) for n in range(0, 16) if (z := [q['gap'] for q in s if q['n'] == n])})
# Winding up: the arm stands still (<10 mm/s) and the gap is large; does it grow to the next decision, and does it ever come back?
at = {(q['attempt'], q['n']): q for q in s}; stuck = [q for q in s if q['gap'] > 12 and q['speed'] < 10]; nxt = [at[q['attempt'], q['n'] + 1]['gap'] - q['gap'] for q in stuck if (q['attempt'], q['n'] + 1) in at]
print('stuck decisions', len(stuck), 'of', len(s), 'in', len({q['attempt'] for q in stuck}), 'of', len({q['attempt'] for q in s}), 'attempts; change of the gap to the next decision (10 50 90%)', np.percentile(nxt, (10, 50, 90)).round(1) if nxt else None)
for w in (True, False):
    a = {q['attempt'] for q in s if q['success'] == w}; print('success' if w else 'failure', len(a), 'attempts, with a stuck decision:', len(a & {q['attempt'] for q in stuck}))
lim = np.percentile(np.abs([q['joints'] for q in rows if q['kind'] == 'recording']), 99.9, 0); j = np.abs([q['joints'] for q in s]); print('limit = 99.9% of recordings, deg', lim.round(1), '-> touches', f'{np.mean((j > lim).any(1)):.1%}', 'of policy decisions;', f'{np.mean((j > 1.5 * lim).any(1)):.1%} at 1.5 times')
