"""usage: broken.py PROCESSES [corrections|ordinary]. How the strokes of each push ended, told from the motion alone.

A stroke = ticks in a row of phase 'push'. Told from the motion:
missed        the piece moved under 3 mm although it was over 8 mm from its goal
broken off    another stroke follows, the piece was over 8 mm from the goal, and at the end it still went along with the hand (over half its way in the last 0.2 s)
              while the hand's order was still at speed (over 20 mm/s; it slows down before it arrives)
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import pickle
import random
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
from strokes import B, DATA

state = {}


def row_of(item):
    rid, folder = item
    folder = Path(folder)
    try:
        doc = json.loads((folder / 'trajectory.json').read_text())
        if doc['command']['phrase'] != 'push':
            return None
        if 'arm' not in state:
            state['arm'] = planner.Arm(str(DATA / 'robot' / ROBOT))
        arm = state['arm']
        rec = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
        entry = doc.get('correction') or {}
        d, target, goal = int(entry.get('decision_tick') or doc.get('prefix_ticks') or 0), rec.command['target_index'], np.array(rec.command['goal_xy'])
        phase, q, asked = rec['tick_phase'][d:], rec['tick_joint_positions_rad'][d:], rec['requested_joint_targets_rad'][d:]
        bodies, ticks = rec['body_poses_xyz_wxyz'][:, target].astype(float), rec.observation_ticks - d
        raw = rec.parts[target]
        cloud = planner.surface_points(json.dumps(raw) if isinstance(raw, dict) else raw)

        def centre(t):
            i = np.clip(np.searchsorted(ticks, t), 1, len(ticks) - 1)
            u = np.clip((t - ticks[i - 1]) / max(ticks[i] - ticks[i - 1], 1), 0, 1)
            a, b = (planner.box_centre(cloud @ planner.rotation(p[3:]).T + p[:3])[:2] for p in (bodies[i - 1], bodies[i]))
            return a + (b - a) * u
        on = np.flatnonzero(phase == 'push')
        strokes = []
        for part in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else ():
            a, b = int(part[0]), max(int(part[0]), int(part[-1]) - 200)  # The phase goes on for 0.4 s after the stroke: the order is taken back and the hand stands.
            e = max(a, b - 100)
            p0, p1, pe, h0, he, h1 = centre(a), centre(b), centre(e), arm.site(q[a])[:2], arm.site(q[e])[:2], arm.site(q[b])[:2]
            order = np.linalg.norm(arm.site(asked[b])[:2] - arm.site(asked[max(a, b - 25)])[:2]) / max(min(b - a, 25), 1) * 500
            strokes.append(dict(seconds=(b - a) / 500, start_mm=float(np.linalg.norm(goal - p0) * 1e3), left_mm=float(np.linalg.norm(goal - p1) * 1e3), moved_mm=float(np.linalg.norm(p1 - p0) * 1e3), hand_mm=float(np.linalg.norm(h1 - h0) * 1e3),
                                last_piece=float(np.linalg.norm(p1 - pe) * 1e3), last_hand=float(np.linalg.norm(h1 - he) * 1e3), order_speed=float(order * 1e3)))
        for i, s in enumerate(strokes):
            more = i + 1 < len(strokes)
            s['told'] = 'missed' if s['moved_mm'] < 3 and s['start_mm'] > 8 else 'broken off' if more and s['left_mm'] > 8 and s['last_piece'] > .5 * s['last_hand'] and s['last_hand'] > 2 and s['order_speed'] > 20 else 'followed by another' if more else 'last'
        return dict(id=rid, folder=str(folder), pile=doc['pile_id'], strokes=strokes, ends=(doc.get('outcome') or {}).get('ends'), created=doc.get('created_at') or doc.get('provenance', {}).get('created_at'))
    except Exception as error:
        return dict(id=rid, error=f'{type(error).__name__}: {error}')


def main():
    kind = sys.argv[2]
    links = json.loads(Path('/tmp/audit/ordinary.json' if kind == 'ordinary' else '/tmp/audit/held.json' if kind == 'held' else '/tmp/audit/links.json').read_text())['link']
    items = [(i, s.replace('/Volumes/App Storage/lego-robot/planner', str(B))) for i, s in links.items()]
    if kind == 'corrections':
        items = random.Random(3).sample(items, 1500)
    with multiprocessing.get_context('spawn').Pool(int(sys.argv[1]), maxtasksperchild=20) as pool:
        rows = []
        for n, r in enumerate(pool.imap(row_of, items, chunksize=10)):
            if r:
                rows.append(r)
            if n % 500 == 0:
                print(n, file=sys.stderr, flush=True)
    Path(f'/tmp/audit/broken-{kind}.pkl').write_bytes(pickle.dumps(rows))
    bad = [r for r in rows if 'error' in r]
    rows = [r for r in rows if 'error' not in r and r['strokes']]
    print(kind, len(rows), 'pushes with a stroke;', len(bad), 'unreadable', Counter(r['error'] for r in bad).most_common(3))
    if kind != 'ordinary':
        table = Counter()
        for r in rows:
            for s, e in zip(r['strokes'], r['ends']):
                table[e + (' (piece moved)' if e == 'missed' and s['moved_mm'] >= 3 else ''), s['told']] += 1
        print('stored end against told from the motion:')
        for k, v in sorted(table.items()):
            print('  ', k, v)
    n = len(rows)
    share = lambda f: f'{sum(map(f, rows))} of {n} = {100 * sum(map(f, rows)) / n:.1f} %'
    print('first stroke missed:', share(lambda r: r['strokes'][0]['told'] == 'missed'))
    print('any stroke missed:', share(lambda r: any(s['told'] == 'missed' for s in r['strokes'])))
    print('first stroke broken off while the piece went along:', share(lambda r: r['strokes'][0]['told'] == 'broken off'))
    print('any stroke broken off so:', share(lambda r: any(s['told'] == 'broken off' for s in r['strokes'])))
    print('more than one stroke:', share(lambda r: len(r['strokes']) > 1), Counter(len(r['strokes']) for r in rows))
    off = [s for r in rows for s in r['strokes'] if s['told'] == 'broken off']
    if off:
        print('broken off after this share of the way (piece):', np.quantile([s['moved_mm'] / s['start_mm'] for s in off], [.1, .5, .9]).round(2), 'hand went mm', np.quantile([s['hand_mm'] for s in off], [.1, .5, .9]).round())
    print(f'BROKEN-DONE {kind}')


if __name__ == '__main__':
    main()
