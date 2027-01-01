"""WHY EMPTY at the right height, and the distance from the robot (262ce8a1, Jan 1 08:20Z). Reads retries.json (run retries.py first). CPU, 3 processes. usage: empty_why.py
For every empty closing within 10 mm of the right height and under 60 mm beside: how far beside the piece's middle, how far the piece moved while the jaws fell, whether the jaws stopped open (something between them), whether another piece moved or rose instead. How far the hand is TURNED against a grasp that fits needs the planner: closings for him go to work/retries/for-fits.jsonl."""
from collections import Counter, defaultdict
import json
from multiprocessing import Pool
import os
from pathlib import Path

import numpy as np

P = Path(os.environ['LEGO_PLANNER'])
ZERO, SHUT = 9.1, np.radians(6.)


def look(job):
    from push_panel import hand
    r, command, target = job
    m, d = (np.load(P / 'loop/plays' / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    t0 = float(d['time_s'][0])
    first = int(np.searchsorted(t, t0 - 1e-6))
    t, q, b = t[first:] - t[first], q[first:], b[first:, :, :3]
    out = []
    for k, c in enumerate(r['closings']):
        i = int(np.searchsorted(t, c['at'] - .005))
        later = r['closings'][k + 1]['at'] if k + 1 < len(r['closings']) else t[-1]
        e = min(int(np.searchsorted(t, min(t[i] + 1.5, later))), len(q) - 1)
        low = i + int(np.argmin(q[i:e + 1, 5]))  # Where the jaws are most shut.
        moved = 1e3 * np.linalg.norm(b[low] - b[i], axis=1)
        end = min(int(np.searchsorted(t, min(t[low] + 2., later))), len(q) - 1)
        rose = 1e3 * (b[end, :, 2] - b[i, :, 2])
        others = np.arange(b.shape[1]) != target
        h = hand(q[low])
        near = 1e3 * np.linalg.norm(b[low] - h, axis=1)
        out.append(dict(attempt=r['attempt'], k=k, step=r['step'], command=command, at=c['at'] + t0, high=c['high'] - ZERO, side=c['side'], held=c['held'], own_moved=float(moved[target]), jaw=float(q[low, 5]), other_moved=float(moved[others].max()), other_rose=float(rose[others & (near < 45)].max(initial=-99)), nearer=int((near[others] < near[target]).sum())))
    return dict(attempt=r['attempt'], reach=1e2 * float(np.hypot(*b[0, target, :2])), ok=r['ok'], first=r['closings'][0] if r['closings'] else None, start=r['start'], rows=out)


def main():
    attempts = {a['attempt']: a for a in map(json.loads, (P / 'loop/plays/attempts.jsonl').read_text().splitlines())}
    plays = json.loads(Path('retries.json').read_text())['plays']
    with Pool(3) as pool:
        rows = pool.map(look, [(r, attempts[r['attempt']]['command'], attempts[r['attempt']]['target']) for r in plays], chunksize=8)
    Path('empty-why.json').write_text(json.dumps(rows))
    every = [c for r in rows for c in r['rows']]
    good = [c for c in every if c['held']]
    print('jaws most shut, degrees: closings that hold', np.degrees(np.percentile([c['jaw'] for c in good], [5, 50, 95])).round(1), 'empty', np.degrees(np.percentile([c['jaw'] for c in every if not c['held']], [5, 50, 95])).round(1))
    own = [c for c in every if not c['held'] and abs(c['high']) <= 10 and c['side'] < 60]
    tests = [('beside over 15 mm', lambda c: c['side'] > 15), ('jaws stopped open by something (over 6 deg), another piece nearer', lambda c: c['jaw'] > SHUT and c['nearer'] > 0), ('another piece rose over 8 mm with the hand', lambda c: c['other_rose'] > 8), ('told piece pushed over 5 mm while closing', lambda c: c['own_moved'] > 5), ('jaws stopped open, told piece nearest', lambda c: c['jaw'] > SHUT and c['nearer'] == 0)]
    print(len(own), 'empty closings at the right height; each share for itself, then in this order without the ones before')
    left = own
    for name, f in tests:
        now = [c for c in left if f(c)]
        print(f"   {name}: {np.mean([f(c) for c in own]):.0%} | {len(now) / len(own):.0%}")
        left = [c for c in left if not f(c)]
    print(f'   rest: {len(left) / len(own):.0%}')
    for name, some in (('hold', [c for c in good if abs(c['high']) <= 10]), ('empty', own)):
        print(f"   beside the middle, those that {name}: median {np.median([c['side'] for c in some]):.0f} mm, over 15 mm {np.mean([c['side'] > 15 for c in some]):.0%}; pushed over 5 mm {np.mean([c['own_moved'] > 5 for c in some]):.0%}")
    print('\nBY DISTANCE of the piece from the robot at the start')
    for title, keep in (('ordinary places', lambda r: 'loop-places' in r['start']), ('far tasks', lambda r: 'loop-far' in r['start']), ('all', lambda r: True)):
        for low, high in ((0, 24), (24, 28), (28, 33), (33, 60)):
            some = [r for r in rows if low <= r['reach'] < high and keep(r)]
            if some:
                f = [r['first'] for r in some if r['first']]
                print(f"   {title}, {low}-{high} cm: {len(some)} plays | success {sum(r['ok'] for r in some)} ({np.mean([r['ok'] for r in some]):.0%}) | first closing holds {sum(c['held'] for c in f)} of {len(some)} ({sum(c['held'] for c in f) / len(some):.0%}) | first closing height error {np.median([c['high'] - ZERO for c in f]):+.0f} mm, over 10 too high {np.mean([c['high'] - ZERO > 10 for c in f]):.0%}, beside {np.median([c['side'] for c in f]):.0f} mm | empty closings a play {np.mean([sum(not c['held'] for c in r['rows']) for r in some]):.1f}")
    folder = P / 'work/retries'
    folder.mkdir(exist_ok=True)
    pick = [own[i] for i in np.random.default_rng(0).choice(len(own), min(300, len(own)), replace=False)] + [good[i] for i in np.random.default_rng(1).choice(len(good), min(100, len(good)), replace=False)]
    (folder / 'for-fits.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in pick))
    print('for the planner:', len(pick))


if __name__ == '__main__':
    main()
