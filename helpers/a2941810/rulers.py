"""THE PLANNER'S OWN ANSWER THROUGH THE RULERS (262ce8a1, Jan 1 11:35Z, after learn_check had compared orders with measured places).
  planner_reading(r)   where the planner's closing lies if its lesson is read exactly as a plan of the model is: from the ORDERS
  again()              the distance checks of 390, 560, 720 and 880 with that as zero, beside the old reading
  second()             how RIGHT another, equally good answer of the planner for the same piece scores (not by construction)
Tests: test_rulers.py. usage: rulers.py again | second"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b

W = Path(__file__).parent
NORM = json.loads((b.ROOT / 'outputs/loop-1-fork-390/weights-880-mean/metadata.json').read_text())['normalization']


def orders(sample, limits, actions=None):
    """The orders in radians that these actions stand for, by default the lesson's own."""
    from so101.trajectory_data import decode_actions, decode_joints
    last = (np.asarray(sample['history_action'])[-1] * np.asarray(NORM['action_std']) + np.asarray(NORM['action_mean'])).astype(np.float32)
    return decode_joints(decode_actions(np.asarray(sample['actions'] if actions is None else actions, np.float32), last, NORM), limits)


def closing(plan):
    """Row and hand place of a plan's closing, as all my checks read it."""
    k = int(b.closes(plan))
    return k, np.asarray(b.p.hand(plan[min(k, 49)]), float)


def held_rows():
    return [r for f in ('held-sets-1.pkl', 'held-sets-2.pkl') for r in pickle.loads((W / f).read_bytes())]


def zero_of(rows):
    """What the distance check reads for the planner's own answer, mm short of the measured grasp (negative: too far)."""
    zero = {}
    for r in rows:
        k, place = closing(orders(r['sample'], r['limits']))
        zero[r['name'], r['frame']] = 1e3 * float((r['grasp'] - place) @ r['ray']) if k < 50 else np.nan
    return zero


def again():
    zero = zero_of(held_rows())
    sets = {n: {(x['name'], x['frame']): x for x in json.loads((W / f'held-loop-1-fork-390-weights-{n}-mean.json').read_text())} for n in (390, 560, 720, 880)}
    keys = [k for k in sorted(sets[390]) if np.isfinite(zero[k])]
    depth, group, shift = (np.array([f(k) for k in keys]) for f in (lambda k: sets[390][k]['depth'], lambda k: sets[390][k]['set'], lambda k: zero[k]))
    way = np.array([sets[390][k]['short'] for k in keys])
    import contextlib
    import io
    names, sys.argv = {'__file__': str(W / 'held_untaught.py')}, ['', *[f'loop-1-fork-390-weights-{n}-mean' for n in (390, 880)]]
    with contextlib.redirect_stdout(io.StringIO()):
        exec((W / 'held_untaught.py').read_text(), names)  # Which piece each answer asks for, and which were ever taught.
    never = np.array([names['piece'][k[0]] not in names['taught'] for k in keys])
    for n, own in sets.items():
        old = np.array([own[k]['plan_short'] for k in keys])
        fixed, line = old - shift, []
        for title, m in (('80-95', (depth >= 80) & (depth < 95)), ('over 95', depth >= 95), ('over 95 never taught', (depth >= 95) & never)):
            f = lambda v: f'within 10 {np.mean(abs(v[m]) <= 10):.0%}, short {np.mean(v[m] > 10):.0%}, too far {np.mean(v[m] < -10):.0%}, median {np.median(v[m]):+.1f}'
            line.append(f'{title} ({m.sum()}): OLD {f(old)} | NEW {f(fixed)}')
        inner = lambda v: v - np.array([v[group == g].mean() for g in group])
        slope = lambda x, y: float((inner(x) * inner(y)).sum() / (inner(x) ** 2).sum())
        print(n, *line, sep='\n   ')
        print('   mm of planned way for each mm of the planner\'s way: OLD', round(slope(way, way - old), 2), '| NEW', round(slope(way - shift, way - old), 2), '| the planner itself by the old reading', round(slope(way, way - shift), 2))


def second():
    """Pairs of lessons for the same piece in the same place from different starts."""
    from so101.trajectory_data import load_trajectory
    from wrist_side import beside, pose
    lines = [json.loads(x) for f in ('answered', 'answered-held') for x in (b.P / f'loop/{f}.jsonl').read_text().splitlines()]
    of, rng = {}, np.random.default_rng(0)
    for a in lines:
        if a['command'] == 'grasp' and a.get('target') is not None:
            of.setdefault((a['trajectory'].split('/')[0], a['target']), []).append(a)
    many = [k for k, v in of.items() if len(v) > 2]
    found = {'same set': [], 'other lesson of the piece': []}

    def read(a):
        t = load_trajectory(b.P / 'loop/answered/trajectories' / a['trajectory'])
        q, piece = np.asarray(t['joint_positions_rad'], float), np.asarray(t['body_poses_xyz_wxyz'][0], float)[a['target']]
        k = min(a['frames']['closes'], len(q) - 1)  # Measured against measured here.
        return np.asarray(b.p.hand(q[k]), float), pose(q[k]), piece
    for i in rng.permutation(len(many))[:400]:
        own = of[many[i]]
        one = own[int(rng.integers(len(own)))]
        for title, others in (('same set', [a for a in own if a is not one and a.get('line') and a.get('line') == one.get('line')]), ('other lesson of the piece', [a for a in own if a is not one and (not a.get('line') or a.get('line') != one.get('line'))])):
            if others:
                try:
                    (h, p, x), (g, q, y) = read(one), read(others[int(rng.integers(len(others)))])
                except (FileNotFoundError, KeyError):
                    continue
                if np.linalg.norm(x[:3] - y[:3]) < .002:
                    found[title].append((1e3 * np.linalg.norm(h - g), float(beside(p, q))))
    for title, v in found.items():
        v = np.array(v)
        if len(v):
            print(f'{title}: {len(v)} pairs | RIGHT (6 mm, 12 deg) {np.mean((v[:, 0] <= 6) & (v[:, 1] <= 12)):.0%} | within 10 mm, 20 deg {np.mean((v[:, 0] <= 10) & (v[:, 1] <= 20)):.0%} | apart {np.median(v[:, 0]):.1f} mm, {np.median(v[:, 1]):.0f} deg')


if __name__ == '__main__':
    dict(again=again, second=second)[sys.argv[1]]()
