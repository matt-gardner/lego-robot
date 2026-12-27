"""How corrections that start pressed onto something get down. From the files, no simulation. usage: pressed_down.py DATA COLLECTION.json WHERE.json OUT.json

Pressed as in a2941810's blocked_taught.py: jaws not closing yet, within 40 mm of the later grasp, order 4 mm or more under the hand, the hand still over the last 0.1 s, 3 mm or more above the grasp.
From the decision until the jaws begin to close, every 20 ms: which pieces the arm's collision shapes touch (under 0.4 mm), from above (up over 0.5) or from the side; how far the hand goes level meanwhile;
how far every piece moves.

Fixed before the first look:
goes up      rises 4 mm or more before the jaws close
DRAGS        does not, and slides level for 2 mm or more while a finger stands on a piece's upper side; ``over own`` or ``over neighbour``
PUSHES       does not, and moves a neighbour by over 2 mm or the told piece by over 3 mm before the jaws close
clean        neither
"""
from collections import Counter
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from in_picture import View
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

NEAR = .0004


def main():
    data, collection, where, out = map(Path, sys.argv[1:5])
    place_error.begin(data)
    arm, doc, where, rows = place_error.ARM, json.loads(collection.read_text()), json.loads(where.read_text()), []
    count = Counter()
    for name, row in sorted(doc['recordings'].items()):
        if row['command'] != 'grasp' or row['trajectory'] not in where:
            count['folder unknown'] += row['command'] == 'grasp'
            continue
        folder = Path(where[row['trajectory']])
        with np.load(folder / 'motion.npz') as file:
            q, told, phase = file['tick_joint_positions_rad'].astype(float), file['requested_joint_targets_rad'].astype(float), file['tick_phase']
            begin = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
            closes = np.flatnonzero(phase[begin:] == 'close')
            if not len(closes) or begin < 60:
                continue
            close = begin + int(closes[0])
            here, goal = arm.site(q[begin]), arm.site(q[close])
            if np.linalg.norm(here[:3] - goal[:3]) > .04 or here[2] - arm.site(told[begin - 1])[2] < .004 or abs(here[2] - arm.site(q[begin - 50])[2]) > .0005 or here[2] - goal[2] < .003:
                continue
            bodies, times = file['body_poses_xyz_wxyz'].astype(float), file['time_s']
        recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
        frame = lambda tick: min(len(bodies) - 1, int(np.searchsorted(times, tick * .002 + 1e-9, side='right')) - 1)
        target = recording.command['target_index']
        view = View(arm, planner.Scene(recording.pile.part_bytes, bodies[frame(begin)], recording.static_boxes), target)
        mj, model, state = view.mj, view.model, view.data
        names = [model.body(int(b)).name for b in model.geom_bodyid]
        mine = [g for g, n in enumerate(names) if n.startswith(('gripper', 'moving_jaw'))]
        close_by = set(np.flatnonzero(np.linalg.norm(bodies[frame(begin)][:, :2] - here[:2], axis=1) < .12))
        pieces = [g for g, n in enumerate(names) if n.startswith('piece') and int(n[5:]) in close_by]
        hands, on = [], []
        for tick in range(begin, close + 1, 10):
            state.qpos[view.joints] = q[tick]
            body = bodies[frame(tick)]
            state.mocap_pos[view.mocap], state.mocap_quat[view.mocap] = body[:, :3], body[:, 3:]
            mj.mj_fwdPosition(model, state)
            touched, ends = {}, np.zeros(6)
            for g in mine:
                for h in pieces:
                    away = mj.mj_geomDistance(model, state, g, h, .001, ends)
                    if away < NEAR:
                        way = ends[:3] - ends[3:]
                        up = float(way[2] / max(np.linalg.norm(way), 1e-9)) * (1 if away >= 0 else -1)
                        piece = int(names[h][5:])
                        touched[piece] = max(touched.get(piece, -1), up)
            hands.append(arm.site(q[tick])[:3] * 1e3)
            on.append(touched)
        hands = np.array(hands)
        steps = np.linalg.norm(np.diff(hands[:, :2], axis=0), axis=1)
        stands = {who: float(sum(s for s, a, b in zip(steps, on, on[1:]) if all(any(up > .5 and (piece == target) == (who == 'own') for piece, up in t.items()) for t in (a, b)))) for who in ('own', 'neighbour')}
        moved = np.linalg.norm(bodies[frame(close), :, :3] - bodies[frame(begin), :, :3], axis=1) * 1e3
        neighbour = float(np.delete(moved, target).max(initial=0.))
        rise = float(hands[:, 2].max() - hands[0, 2])
        first = {('own' if piece == target else f'neighbour {piece}'): round(up, 2) for piece, up in on[0].items()}
        words = 'goes up' if rise >= 4 else 'DRAGS over neighbour' if stands['neighbour'] >= 2 else 'DRAGS over own' if stands['own'] >= 2 else 'PUSHES' if neighbour > 2 or moved[target] > 3 else 'clean'
        rows.append(dict(id=name, folder=str(folder), kind=doc['corrections'][name]['kind'], verdict=words, rise=rise, above=float(hands[0, 2] - hands[-1, 2]), level=float(np.linalg.norm(hands[-1, :2] - hands[0, :2])), slid_own=stands['own'], slid_neighbour=stands['neighbour'],
                         own_moved=float(moved[target]), neighbour_moved=neighbour, rests_on=first, pieces=len(moved)))
    out.write_text(json.dumps(rows, indent=0))
    print(len(rows), 'start pressed 3 mm or more above their grasp', dict(count))
    print(Counter(row['verdict'] for row in rows).most_common())
    print('at the start on:', Counter('+'.join(sorted({key.split()[0] for key in row['rests_on']})) or 'nothing found' for row in rows).most_common())
    print('of those that do not go up:', Counter(('+'.join(sorted({key.split()[0] for key in row['rests_on']})) or 'nothing found', row['verdict']) for row in rows if row['verdict'] != 'goes up').most_common())
    for row in rows:
        if row['verdict'] not in ('goes up', 'clean'):
            print('  ', row['verdict'], row['id'], row['kind'], *(f'{key} {row[key]:.1f}' for key in ('above', 'level', 'rise', 'slid_own', 'slid_neighbour', 'own_moved', 'neighbour_moved')), row['rests_on'])


if __name__ == '__main__':
    main()
