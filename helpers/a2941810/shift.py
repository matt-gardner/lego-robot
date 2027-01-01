"""Do the plans carry a common shift? Signed errors of stored plans, on the CPU. usage: shift.py

Error = place of the hand if the planned targets were reached, minus the same for the planner's or recording's targets.
out = along the line from the base through the hand (plus is further out), up = height, side = across.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory

W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
S = W / 'score'
kept, meta, windows = pickle.loads((S / 'rendered.pkl').read_bytes()), json.loads((S / 'states.json').read_text()), json.loads((S / 'windows.json').read_text())
norm = json.loads((ROOT / 'outputs/entity-sft-corrections-1/training/kept/012363/metadata.json').read_text())
norm = norm.get('normalization', norm.get('statistics', norm))
robot = robot_of(load_trajectory(ROOT / 'data/trajectories' / windows[0]['trajectory']))
found = {n: np.load(S / f'{n}.npz') for n in ('k', 's1000')}
ROWS, NAMES = (14, 29, 49), ('pan', 'lift', 'elbow', 'wrist', 'roll')


def span(v, piles):
    own = defaultdict(list)
    [own[p].append(x) for p, x in zip(piles, v)]
    m = np.array([np.mean(x) for x in own.values()])
    if len(m) < 5:
        return f'{m.mean():+6.1f} ({len(m)} piles)     '
    d = m[rng.integers(len(m), size=(4000, len(m)))].mean(1)
    return f'{m.mean():+6.1f} [{np.percentile(d, 2.5):+5.1f} {np.percentile(d, 97.5):+5.1f}]'


def rad(x, limits):
    return np.clip(decode_joints(np.asarray(x, float), limits), np.asarray(limits)[:, 0], np.asarray(limits)[:, 1])


def parts(at, ref):
    u = ref[:2] / np.linalg.norm(ref[:2]); d = (at - ref) * 1e3
    return np.array([d[:2] @ u, d[2], d[1] * u[0] - d[0] * u[1]])


def collect(part):
    samples = [s for s, _ in kept['cache']] if part == 'windows' else kept['samples']
    limits = kept['limits'][0]
    rows = []
    for i, s in enumerate(samples):
        state = s['history_state'].numpy() * np.array(norm['state_std']) + np.array(norm['state_mean'])
        last = s['history_action'].numpy()[-1] * np.array(norm['action_std']) + np.array(norm['action_mean'])
        now, before, order = (robot.hand(q) for q in rad(np.stack([state[-1], state[0], last]), limits))
        want = rad(found['k'][f'{part}_wanted'][i], limits); aim = np.array([robot.hand(want[r]) for r in ROWS])
        r = dict(command=windows[i]['command'] if part == 'windows' else meta['states'][i].split('/')[0], pile=windows[i]['recording'].split('-')[0] if part == 'windows' else meta['piles'][i],
                 moving=float(np.linalg.norm(now - before) * 1e3 / .1), go=float(np.linalg.norm(aim[2] - now) * 1e3), needs=parts(aim[2], now), wound=parts(order, now), turn=float(np.degrees(np.abs(last - state[-1])[:5].max() * np.pi / 180)))
        for n in found:
            plan = rad(found[n][f'{part}_plans'][0, i], limits)
            r[n] = np.array([parts(robot.hand(plan[k]), a) for k, a in zip(ROWS, aim)])
            way = (aim - now) * 1e3
            r[n + 'gain'] = np.array([((robot.hand(plan[k]) - now) * 1e3) @ w / max(w @ w, 1) for k, w in zip(ROWS, way)])
            r[n + 'joint'] = np.degrees(plan - want)[list(ROWS)][:, :5]
            # What each joint's error alone does to the hand.
            r[n + 'by'] = np.array([parts(robot.hand(np.where(np.arange(6) == j, plan[49], want[49])), aim[2]) for j in range(5)])
        rows.append(r)
    return rows


for part, title in (('states', 'CORRECTION EVALUATION'), ('windows', 'ORDINARY VALIDATION WINDOWS')):
    rows = collect(part)
    print(f'\n==== {title}: {len(rows)} plans, one draw; mean of piles, 95% range')
    groups = [('all', lambda r: True), *[(c, lambda r, c=c: r['command'] == c) for c in ('grasp', 'place', 'push', 'view')]]
    for a in ('grasp', 'place', None):
        t = a or 'all'
        groups += [(f'{t}, short way <40 mm', lambda r, a=a: r['command'] == (a or r['command']) and r['go'] < 40), (f'{t}, long way', lambda r, a=a: r['command'] == (a or r['command']) and r['go'] >= 40)]
    groups += [('standing', lambda r: r['moving'] < 20), ('moving', lambda r: r['moving'] >= 20), ('must go out >15', lambda r: r['needs'][0] > 15), ('must come in >15', lambda r: r['needs'][0] < -15), ('out/in within 15', lambda r: abs(r['needs'][0]) <= 15), ('must go down >15', lambda r: r['needs'][1] < -15), ('must go up >15', lambda r: r['needs'][1] > 15)]
    for title, keep in groups:
        own = [r for r in rows if keep(r)]
        if len(own) < 8:
            continue
        p = [r['pile'] for r in own]
        print(f"{title} ({len(own)}); planner goes {np.mean([r['needs'] for r in own], 0).round(0)} mm; order ahead of hand {np.mean([r['wound'] for r in own], 0).round(1)}")
        for c, name in enumerate(('out', 'up', 'side')):
            print(f'   {name:5}' + ' | '.join(f"{n} " + ' '.join(f"{np.mean([r[n][t, c] for r in own]):+5.1f}" for t in range(2)) + ' ' + span([r[n][2, c] for r in own], p) for n in found) + ' | new-k ' + span([r['s1000'][2, c] - r['k'][2, c] for r in own], p))
    big = [r for r in rows if r['go'] > 30]
    print('share of the planner\'s way done after 0.5/1.0/1.7 s (way > 30 mm), median:', {n: np.median([r[n + 'gain'] for r in big], 0).round(2).tolist() for n in found}, len(big))
    p = [r['pile'] for r in rows]
    print('by joint after 1.7 s: error in degrees, then what that joint alone does out / up, mm')
    for j, name in enumerate(NAMES):
        print(f'   {name:6}' + ' | '.join(f"{n} {np.mean([r[n + 'joint'][2, j] for r in rows]):+5.2f} deg, out {np.mean([r[n + 'by'][j, 0] for r in rows]):+5.1f} up {np.mean([r[n + 'by'][j, 1] for r in rows]):+5.1f}" for n in found) + ' | new-k deg ' + span([r['s1000joint'][2, j] - r['kjoint'][2, j] for r in rows], p))
    print('regression of the outward error (1.7 s) on the outward way asked: intercept, slope', {n: np.polyfit([r['needs'][0] for r in rows], [r[n][2, 0] for r in rows], 1)[::-1].round(2).tolist() for n in found})
    print('same for height', {n: np.polyfit([r['needs'][1] for r in rows], [r[n][2, 1] for r in rows], 1)[::-1].round(2).tolist() for n in found})
