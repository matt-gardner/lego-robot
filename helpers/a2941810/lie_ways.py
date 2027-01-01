"""Turns with every fitting grasp counted: what the plans do, and what the box could tell. CPU. usage: lie_ways.py"""
from collections import defaultdict
import json, os, pickle, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
import torch
from so101.control_model.modeling_entity_smolvla import lie_between_jaws
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
K = pickle.loads((W / 'turn/rendered.pkl').read_bytes()); F = {n: np.load(W / f'turn/{n}.npz') for n in os.environ.get('NAMES', 'k,s1000').split(',')}; ways = {(r['view'], r['key']): r for r in json.loads((W / 'ways-eval.json').read_text())}
win = json.loads((W / 'score/windows.json').read_text()); t = load_trajectory(ROOT / 'data/trajectories' / win[0]['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits)
norm = json.loads((ROOT / 'outputs/entity-sft-corrections-1/training/kept/012363/metadata.json').read_text())['normalization']
turn = lambda q: robot.frames(np.clip(decode_joints(np.asarray(q, float), l), l[:, 0], l[:, 1]))[4][1]
way = lambda R: np.arctan2(R[1, 0], R[0, 0]); apart = lambda a, ws: np.degrees(min(abs((a - w + np.pi / 2) % np.pi - np.pi / 2) for w in ws))
rows = []
for i, (key, s) in enumerate(zip(K['eval']['keys'], K['eval']['samples'])):
    r = ways[tuple(key)]
    if not r['ways'] or r.get('end') is None: continue
    now = turn(s['history_state'].numpy()[-1] * np.array(norm['state_std']) + np.array(norm['state_mean'])); a = lie_between_jaws(s['entity_box'][[x == 'object' for x in s['roles']].index(True)]).numpy(); ang = np.arctan2(a[1], a[0]) / 2 + np.pi / 2
    v = now @ [np.cos(ang), np.sin(ang), 0]; u = now @ [np.cos(ang + np.pi / 2), np.sin(ang + np.pi / 2), 0]
    rows.append(dict(i=i, pile=r['pile'], view=key[0], ways=r['ways'], left=r['left'], mm=r['mm'], e=float(np.hypot(*a)), check=apart(way(now), [r['way']]), says=apart(np.arctan2(v[1], v[0]), r['ways']), other=apart(np.arctan2(u[1], u[0]), r['ways']), long=r['piece'][0] / r['piece'][1], close=r['close_s'], end=r['end_ok'],
                     chance=np.mean([apart(x, r['ways']) < 15 for x in np.linspace(0, np.pi, 60, endpoint=False)])))
print(len(rows), 'states; own hand direction against 21f1f7ff\'s, largest', round(max(r['check'] for r in rows), 2), 'deg')


def ci(v, p):
    by = defaultdict(list); [by[a].append(float(b)) for a, b in zip(p, v)]; k = list(by); d = [np.mean(np.concatenate([by[k[j]] for j in rng.integers(len(k), size=len(k))])) for _ in range(1000)]; return f'{np.mean(v):.2f} [{np.percentile(d, 2.5):.2f} {np.percentile(d, 97.5):.2f}]'


must = [r for r in rows if r['left'] >= 15]
for title, own in (('all with 15+ deg to a fitting grasp', must), ('within 40 mm', [r for r in must if r['mm'] < 40]), ('40-100 mm', [r for r in must if 40 <= r['mm'] < 100]), ('beyond 100 mm', [r for r in must if r['mm'] >= 100]), ('long pieces (>2:1), within 100 mm', [r for r in must if r['long'] > 2 and r['mm'] < 100]), ('in between, within 100 mm', [r for r in must if 1.3 < r['long'] <= 2 and r['mm'] < 100]), ('near-square (<1.3:1), within 100 mm', [r for r in must if r['long'] <= 1.3 and r['mm'] < 100])):
    if len(own) < 8: continue
    p = [r['pile'] for r in own]; print(f"\n{title}: {len(own)} states, {len(set(p))} piles; middle turn left {np.median([r['left'] for r in own]):.0f} deg; a random direction fits {np.mean([r['chance'] for r in own]):.2f}")
    print('   the two numbers read directly, jaws across the long side: fits', ci([r['says'] < 15 for r in own], p), '| across or along', f"{np.mean([min(r['says'], r['other']) < 15 for r in own]):.2f}", f"| middle error {np.median([r['says'] for r in own]):.0f} deg")
    for name, get in [('planner', lambda i: F[next(iter(F))]['eval_wanted'][i])] + [(f'{n} {k[10:]}', lambda i, n=n, k=k: F[n][k][i]) for n in F for k in F[n].files if k.startswith('eval_plan_')]:
        a, b = [apart(way(turn(get(r['i'])[14])), r['ways']) for r in own], [apart(way(turn(get(r['i'])[49])), r['ways']) for r in own]
        print(f"   {name:12} fits after 0.5 s {np.mean(np.array(a) < 15):.2f}, after 1.7 s {ci(np.array(b) < 15, p)}; middle still to turn {np.median(b):.0f} deg")
