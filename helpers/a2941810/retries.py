"""RETRIES in the loop's plays (262ce8a1, Jan 1 08:10Z): after an empty closing that was over 10 mm too high, is the next closing lower? And how many lessons start there?
Too high = height of the hand over the piece's own middle when the jaws begin to fall, minus the median of that at closings that hold, for pieces lying alike (by how high the piece's middle is over its own lowest corner is unknown here: one median for all, its spread is printed). The piece where it lies at THAT moment. CPU, 3 processes. usage: retries.py"""
from collections import Counter
import json
from multiprocessing import Pool
import os
from pathlib import Path
import re

import numpy as np

P, R = Path(os.environ['LEGO_PLANNER']) / 'loop', Path(os.environ['LEGO_ROOT'])
FALL, LOW = .1, .09


def closings(t, q, b, own):
    """``[(begins, ends)]``: the jaws fall by over FALL in one go, hand below LOW."""
    from push_panel import hand
    jaw, found, f = q[:, 5], [], 1
    while f < len(q):
        if jaw[f] < jaw[f - 1] - .003:
            begin = f - 1
            while f < len(q) - 1 and jaw[f + 1] < jaw[f] - .001:
                f += 1
            if jaw[begin] - jaw[f] > FALL:
                h = hand(q[begin])
                if h[2] < LOW:
                    found.append((begin, f, h))
        f += 1
    joined = []
    for begin, end, h in found:  # A short rest in the closing is no second one: the jaws must have opened again by FALL.
        if joined and jaw[joined[-1][1]:begin + 1].max() - jaw[joined[-1][1]] < FALL:
            joined[-1] = (joined[-1][0], end, joined[-1][2])
        else:
            joined.append((begin, end, h))
    out = []
    for k, (begin, end, h) in enumerate(joined):
        until = joined[k + 1][0] if k + 1 < len(joined) else len(q) - 1
        rise = b[end:until + 1, own, 2] - b[begin, own, 2]
        where = np.flatnonzero(rise > .012)
        held = bool(len(where)) and bool(np.linalg.norm(b[end + where[0], own] - hand(q[end + where[0]])) < .045)
        side = np.linalg.norm(h[:2] - b[begin, own, :2])
        out.append(dict(at=round(float(t[begin]), 2), high=1e3 * float(h[2] - b[begin, own, 2]), side=1e3 * float(side), held=held, xy=[1e3 * float(x) for x in h[:2]], z=1e3 * float(h[2])))
    return out


def play(r):
    m, d = (np.load(P / 'plays' / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    first = int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6))
    return dict(attempt=r['attempt'], step=r['step'], start=r['start'], ok=bool(r['success']), closings=closings(t[first:] - t[first], q[first:], b[first:, :, :3], r['target']))


def lesson(a):
    from push_panel import hand
    f = P / 'answered' / 'trajectories' / a['trajectory']
    try:
        from so101.trajectory_data import load_trajectory
        t = load_trajectory(f)
        q, b = np.asarray(t['joint_positions_rad'][0], float), np.asarray(t['body_poses_xyz_wxyz'][0], float)
        h, own = hand(q), t.command['target_index']
        return dict(kind=a['kind'], source=a['source'], command=a['command'], jaw=float(q[5]), high=1e3 * float(h[2] - b[own, 2]), side=1e3 * float(np.linalg.norm(h[:2] - b[own, :2])), name=a['trajectory'])
    except (FileNotFoundError, KeyError, ValueError) as error:
        return dict(kind=a['kind'], error=repr(error)[:80])


def spread(x):
    return f'{np.median(x):+.0f} (middle half {np.percentile(x, 25):+.0f} to {np.percentile(x, 75):+.0f})' if len(x) else 'none'


def main():
    plays = [r for r in map(json.loads, (P / 'plays/attempts.jsonl').read_text().splitlines()) if (name := re.fullmatch(r'r\d+-s\d+-(\d+)', r['attempt'])) and int(name[1]) >= 1798776767 and r['command'] in ('grasp', 'place') and r.get('motion')]
    answers = [a for f in ('answered', 'answered-held') for a in map(json.loads, (P / f'{f}.jsonl').read_text().splitlines())]
    out = {json.loads(x).get('trajectory') for f in ('withdrawn', 'withdrawn-held') for x in (P / f'{f}.jsonl').read_text().splitlines()}
    wanted = [a for a in answers if a['trajectory'] not in out and a.get('kind') in ('after an empty closing', 'closes empty', 'closed too high', 'closed far beside', 'stands too high')]
    with Pool(3) as pool:
        rows, lessons = pool.map(play, plays, chunksize=8), pool.map(lesson, wanted, chunksize=16)
    Path('retries.json').write_text(json.dumps(dict(plays=rows, lessons=lessons)))
    right = np.array([c['high'] for r in rows for c in r['closings'] if c['held']])
    zero = float(np.median(right))
    print(len(rows), 'plays,', sum(len(r['closings']) for r in rows), 'closings,', len(right), 'held; height over the middle at those that hold', f'{zero:.1f} mm, 10 to 90%', np.percentile(right, [10, 90]).round(1))
    print('empty closings a play', dict(sorted(Counter(min(sum(not c['held'] for c in r['closings']), 6) for r in rows).items())))
    for title, low, high in (('all', 0, 10 ** 9), ('steps up to 550', 0, 550), ('551 to 720', 551, 720), ('after 720', 721, 10 ** 9)):
        own, pairs = [r for r in rows if low <= r['step'] <= high], []
        for r in own:
            pairs += [(c, n) for c, n in zip(r['closings'], r['closings'][1:] + [None]) if not c['held'] and c['high'] - zero > 10 and c['side'] < 60]
        empty = [c for r in own for c in r['closings'] if not c['held']]
        nexts = [(c['high'] - zero, n['high'] - zero, n['held'], np.linalg.norm(np.subtract(c['xy'], n['xy'])), c['z'] - n['z']) for c, n in pairs if n]
        print(f"{title}: {len(own)} plays | empty closings {len(empty)}, over 10 mm too high {len(pairs)} | no further closing after it {sum(n is None for _, n in pairs)}")
        if nexts:
            a, b, held, away, lower = map(np.array, zip(*nexts))
            print(f'    with a next one {len(nexts)}: error {spread(a)} -> {spread(b)} mm | change {spread(b - a)} | next within 10 mm {np.mean(np.abs(b) <= 10):.0%}, again over 10 too high {np.mean(b > 10):.0%}, holds {held.mean():.0%} | less than 5 mm change {np.mean(np.abs(b - a) < 5):.0%} | sideways {np.median(away):.0f} mm')
            for lo, hi in ((10, 17), (17, 25), (25, 40), (40, 99)):
                k = (a >= lo) & (a < hi)
                if k.any():
                    print(f'       {lo}-{hi} too high: {k.sum()}, change {spread((b - a)[k])}, within 10 mm {np.mean(np.abs(b[k]) <= 10):.0%}')
    good = [x for x in lessons if 'error' not in x]
    print(len(answers), 'answers in all; of the kinds near an empty closing', len(good), 'read,', len(lessons) - len(good), 'not')
    for kind in sorted({(x['kind'], x['source'], x['command']) for x in good}):
        own = [x for x in good if (x['kind'], x['source'], x['command']) == kind]
        err = np.array([x['high'] - zero for x in own])
        print('  ', kind, len(own), '| starts over 10 mm too high and under 60 mm beside', int(sum((e > 10) and x['side'] < 60 for e, x in zip(err, own))), '| error', spread(err), '| jaws nearly shut (<15 deg)', sum(x['jaw'] < .26 for x in own))


if __name__ == '__main__':
    main()
