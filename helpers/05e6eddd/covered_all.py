"""usage: covered_all.py OUT.json [FOLDER...]  (run by run.sh) What lies on the pushed piece, for every old push that is not dropped (or the FOLDERs): at the decision (ordinary: at the start) and when its first stroke after that begins. Only reads.

``planner`` is so101.arm_planner.covered. It misses pieces on large plates: its points of a convex hull are only corners, edge and face middles. ``dense`` is the same rule with points every 3 mm on every hull face.
``lies`` counts the pieces whose own middle is over the pushed piece and which are above its surface wherever the two overlap: these really lie on it, the others only lean or reach over its edge.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull, cKDTree, QhullError

from extract import DATA
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
from strokes import B

MAC, STEP, kept = '/Volumes/App Storage/lego-robot/planner', .003, {}


def dense(text):
    if text not in kept:
        points = [planner.surface_points(text)]
        for shape in json.loads(text)['shapes']:
            if shape['kind'] != 'convex_hull':
                continue
            corners = np.asarray(shape['vertices_m'], float).reshape(-1, 3)
            try:
                faces = corners[ConvexHull(corners).simplices]
            except QhullError:
                continue
            for a, b, c in faces:
                n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / STEP))
                u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
                inside = u + v <= 1 + 1e-9
                some = a + u[inside][:, None] * (b - a) + v[inside][:, None] * (c - a)
                points.append(np.asarray(shape['pose']['xyz'], float) + some @ planner.rotation(shape['pose']['quat']).T)
        kept[text] = np.vstack(points)
    return kept[text]


def on_top(raws, poses, target):
    at = lambda i: dense(raws[i]) @ planner.rotation(poses[i, 3:]).T + poses[i, :3]
    mine = at(target)
    tree, low, high = cKDTree(mine[:, :2]), mine[:, :2].min(0) - .004, mine[:, :2].max(0) + .004
    over, lies = 0, 0
    for i in range(len(raws)):
        if i == target or np.linalg.norm(poses[i, :2] - poses[target, :2]) > .3:
            continue
        its = at(i)
        if (its[:, :2].max(0) < low).any() or (its[:, :2].min(0) > high).any():
            continue
        near = tree.query_ball_point(its[:, :2], STEP)
        above = np.array([bool(n) and z > mine[n, 2].max() - .001 for n, z in zip(near, its[:, 2])])
        there = np.array([bool(n) for n in near])
        strictly = np.array([bool(n) and z > mine[n, 2].max() + .001 for n, z in zip(near, its[:, 2])])
        if strictly.any() and its[strictly, 2].max() > mine[:, 2].max() - .001:
            over += 1
        middle = (its.min(0) + its.max(0)) / 2
        lies += bool(there.any() and tree.query(middle[:2])[0] < STEP and above[there].mean() > .8 and strictly.any())  # Judged where the two overlap, as the pushed piece may be tilted.
    return over, lies


def main():
    drop = {x.split('/')[-1] for name in ('FINAL-A-corrections.txt', 'FINAL-A-ordinary-training.txt', 'FINAL-A-ordinary-HELD-OUT-not-removed.txt') for x in (B / 'results/content-audit/drop' / name).read_text().split()}
    jobs = [('given', f) for f in sys.argv[2:]] or [(name, f) for name in ('ordinary', 'links') for f in json.loads(Path(f'/tmp/audit/{name}.json').read_text())['link'].values()]
    count, bad, rows = Counter(), [], []
    for name, folder in jobs:
        folder = Path(folder.replace(MAC, str(B)))
        if name != 'given' and folder.name in drop or json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] != 'push':
            continue
        try:
            rec = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
            bodies, phase, target = rec['body_poses_xyz_wxyz'].astype(float), rec['phase'], rec.command['target_index']
            k = min(int(np.searchsorted(rec.observation_ticks, (rec.doc.get('correction') or {}).get('decision_tick') or 0)), len(bodies) - 1)
            strokes = np.flatnonzero(phase[k:] == 'push')
            first = k + int(strokes[0]) if len(strokes) else k
            raws = [json.dumps(p) if isinstance(p, dict) else p.decode() if isinstance(p, bytes) else p for p in rec.parts]
            row = dict(set=name, folder=str(folder), stage=str(phase[k]))
            for when, j in (('decision', k), ('stroke', first)):
                row[when] = on_top(raws, bodies[j], target)
        except Exception as error:
            bad.append((str(folder), f'{type(error).__name__}: {error}'[:120]))
            continue
        count[name] += 1
        for when in ('decision', 'stroke'):
            count[f'{name}, over it at the {when}'] += row[when][0] > 0
            count[f'{name}, lies on it at the {when}'] += row[when][1] > 0
        if name == 'given' or sum(row['decision']) or sum(row['stroke']):
            rows.append(row)
        if name == 'given':
            print(folder.parent.name, folder.name[:13], row)
    Path(sys.argv[1]).write_text(json.dumps(dict(count=dict(count), bad=bad, rows=rows), indent=1))
    print(json.dumps(dict(count), indent=1), 'unreadable', len(bad), bad[:2])


if __name__ == '__main__':
    main()
