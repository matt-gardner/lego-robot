"""Why more pieces move before the first closing from window 7 on (Jan 1)? The tasks (crowd around the ordered piece, height of it) or the hand (height and place at closing, time)? CPU, short. usage: way_why.py RUN"""
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np


def look(job):
    import way_in
    from push_panel import hand
    window, base, r = job
    x = way_in.look((base, r))
    m, d = (np.load(Path(base) / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    first = int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6))
    t, q, b = t[first:] - t[first], q[first:], b[first:, :, :3]
    end = len(q) - 1 if x['closes_s'] is None else int(np.searchsorted(t, x['closes_s'] - .05))
    own, away = r['target'], np.linalg.norm(b[0] - b[0, r['target']], axis=1)
    some = range(0, end + 1, max(1, end // 60))
    hands = np.array([hand(q[i]) for i in some])
    at = hands[-1]
    return dict(window=window, near=int((away < .04).sum() - 1), own_z=1e3 * b[0, own, 2], file=r['start'].split('_rest')[0].rsplit('-', 1)[0], command=r['command'], any=x['any_mm'] > 10, own=x['own_mm'] > 5, any_mm=x['any_mm'], ok=x['success'], closes=x['closes_s'] if x['closes_s'] is not None else np.nan, hand_z=1e3 * at[2], lowest=1e3 * hands[:, 2].min(), beside=1e3 * np.linalg.norm(at[:2] - b[end, own, :2]), low_s=float(np.mean(hands[:, 2] < .05) * t[end]), jaw=float(q[end, 5]), moved=int((1e3 * np.linalg.norm(b[:end + 1] - b[0], axis=2).max(0) > 10).sum()))


def main():
    jobs = []
    for w in range(1, 10):
        base = f'/tmp/a294-window-{sys.argv[1]}-{w}'
        jobs += [(w, base, r) for r in map(json.loads, Path(base, 'attempts.jsonl').read_text().splitlines())]
    with Pool(3) as pool:
        rows = pool.map(look, jobs, chunksize=4)
    Path('/tmp/a294-way-why.json').write_text(json.dumps(rows))
    parts = [('1-6', [r for r in rows if r['window'] <= 6]), ('7-9', [r for r in rows if r['window'] > 6])]
    for name, own in parts:
        print(name, len(own), 'any', f"{np.mean([r['any'] for r in own]):.0%}", '|', {k: round(float(np.nanmedian([r[k] for r in own])), 2) for k in ('near', 'own_z', 'closes', 'hand_z', 'lowest', 'beside', 'low_s', 'jaw', 'any_mm')}, '| mean near', round(np.mean([r['near'] for r in own]), 2), '| pieces moved a play', round(np.mean([r['moved'] for r in own]), 2), '|', dict(Counter(r['file'] for r in own)))
    for title, f in [(f'near {a}-{b}', lambda r, a=a, b=b: a <= r['near'] <= b) for a, b in ((0, 0), (1, 2), (3, 5), (6, 99))] + [(f'{c}', lambda r, c=c: r['command'] == c and 'far' not in r['file']) for c in ('place',)] + [('far', lambda r: 'far' in r['file'])] + [('low on the table', lambda r: r['own_z'] < 12), ('higher', lambda r: r['own_z'] >= 12)]:
        print(title, ' -> '.join(f"{sum(r['any'] for r in own if f(r))}/{sum(map(f, own))}" for _, own in parts))
    near = np.array([[sum(r['any'] for r in own if min(r['near'], 6) == n), sum(min(r['near'], 6) == n for r in own)] for _, own in parts for n in range(7)], float).reshape(2, 7, 2)
    rate = near[0, :, 0] / np.maximum(near[0, :, 1], 1)
    print('expected in 7-9 at the rates of 1-6 for the same crowd:', round(float((rate * near[1, :, 1]).sum()), 1), 'seen', near[1, :, 0].sum(), 'of', near[1, :, 1].sum())


if __name__ == '__main__':
    main()
