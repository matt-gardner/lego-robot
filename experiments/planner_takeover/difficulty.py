"""How hard is a grasp from rest? Fitted to what the present family of weights did on piles of 40 and more; judged on tasks left out. usage: difficulty.py DATA MADE_DIR OUT.json

Features of the told piece as it lies at the start: room for fingers beside it (points of other pieces within 5 to 25 mm sideways that are not lower than the piece), what lies over it, its height, its size, the size of the heap, its distance from the arm.
"""
import collections
import glob
import json
from pathlib import Path
import sys
import time

import new_starts
import numpy as np
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

DATA, MADE, OUT = map(Path, sys.argv[1:4])
O, LIVE = Path('/mnt/data/lego-planner-takeover/other-commands'), Path('/mnt/dockyard/lego-robot-data/outputs')
SOURCES = [O / 'practice-1', O / 'practice-4', LIVE / 'rl-test-1', O / 'rl-measure-3']
arm = new_starts.begin(DATA)


def features(folder, target):
    trajectory = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
    poses = trajectory['body_poses_xyz_wxyz'][0].astype(float)
    scene = planner.Scene(trajectory.pile.part_bytes, poses, trajectory.static_boxes)
    mine = np.asarray(scene.clouds[target], float)
    mine = mine[::max(1, len(mine) // 200)]
    middle = mine[:, :2].mean(0)
    clouds = [np.asarray(cloud, float) for i, cloud in enumerate(scene.clouds) if i != target]
    clouds = [cloud[::max(1, len(cloud) // 200)] for cloud in clouds if np.linalg.norm(cloud[:, :2] - middle, axis=1).min() < .12]
    others = np.vstack(clouds + [np.full((1, 3), 9.)])
    low, high = mine[:, 2].min(), mine[:, 2].max()
    others = others[np.linalg.norm(others[:, :2] - middle, axis=1) < .12]
    side = np.array([np.linalg.norm(mine[:, :2] - point[:2], axis=1).min() for point in others]) if len(others) else np.array([1.])
    tall = others[:, 2] > low + .3 * (high - low) if len(others) else np.array([False])
    way = np.arctan2(*(others[:, :2] - middle).T[::-1]) if len(others) else np.array([0.])
    blocked = {int(angle // (np.pi / 8)) for angle in way[tall & (side < .02)]}
    over = float(((others[:, 2] > high) & (side < .003)).mean()) if len(others) else 0.
    spread = np.sqrt(np.linalg.eigvalsh(np.cov(mine[:, :2].T))) * 1e3
    return [len(scene.clouds), len(blocked) / 16, float(np.log1p((tall & (side < .02)).sum())), float(((others[:, 2] > high + .01) & (side < .03)).sum() > 5) if len(others) else 0., over * 100, (high - planner.TABLE_Z) * 1e3, *spread, float(np.linalg.norm(middle))]


tasks = collections.defaultdict(lambda: [0, 0, None])
for source in SOURCES:
    path = source / 'attempts/attempts.jsonl'
    for line in map(json.loads, path.read_text().rpartition('\n')[0].splitlines()) if path.exists() else ():
        if line['command'] == 'grasp' and line['pieces'] >= 40 and (line.get('kind') == 'whole' or str(line.get('start')).endswith('_rest')):
            entry = tasks[line['trajectory'].split('/')[0], line['target']]
            entry[0] += bool(line['success'])
            entry[1] += 1
            entry[2] = O.parent / line['recordings'] / 'trajectories' / line['trajectory'] if not str(line['recordings']).startswith('/') else Path(line['recordings']) / 'trajectories' / line['trajectory']
rows = []
for (pile, target), (won, tries, folder) in tasks.items():
    try:
        rows.append((pile, won, tries, features(folder, target)))
        if len(rows) % 20 == 1:
            print(len(rows), 'of', len(tasks), time.strftime('%H:%M:%S'), flush=True)
    except Exception as error:
        print('left out', pile, target, type(error).__name__, str(error)[:80])
piles, won, tries, x = np.array([row[0] for row in rows]), np.array([row[1] for row in rows], float), np.array([row[2] for row in rows], float), np.array([row[3] for row in rows])
weight = np.minimum(tries, 8) / tries
mean, spread = x.mean(0), x.std(0) + 1e-9


def fit(some):
    a, b = np.c_[(x[some] - mean) / spread, np.ones(some.sum())], np.zeros(x.shape[1] + 1)
    for _ in range(60):
        p = 1 / (1 + np.exp(-a @ b))
        gradient = a.T @ (weight[some] * (won[some] - tries[some] * p)) - np.r_[np.full(x.shape[1], 3.), 0] * b
        b += np.linalg.solve((a * (weight[some] * tries[some] * p * (1 - p))[:, None]).T @ a + np.diag(np.r_[np.full(x.shape[1], 3.), .01]), gradient)
    return b


tell = lambda b, y: 1 / (1 + np.exp(-(np.c_[(y - mean) / spread, np.ones(len(y))] @ b)))
guess, parts = np.zeros(len(rows)), np.array([sum(map(ord, pile)) % 10 for pile in piles])
for part in range(10):
    if (parts == part).any():
        guess[parts == part] = tell(fit(parts != part), x[parts == part])
share = won / tries
print(len(rows), 'tasks,', int(tries.sum()), 'tries, success', round(float((won * weight).sum() / (tries * weight).sum()), 2), '; guess and truth on tasks left out: correlation', round(float(np.corrcoef(guess, share)[0, 1]), 2))
for low, high in ((0, .33), (.33, .5), (.5, .67), (.67, 1.01)):
    some = (guess >= low) & (guess < high)
    if some.any():
        print(f'  guess {low} to {high}: {some.sum()} tasks, success {(won[some] * weight[some]).sum() / (tries[some] * weight[some]).sum():.2f}')
b = fit(np.ones(len(rows), bool))
print('weights', dict(zip('pieces blocked near leaning over height narrow long distance'.split(), b.round(2))))
found = {}
for path in sorted(glob.glob(str(MADE / 'states/*.json'))):
    for row in json.loads(Path(path).read_text())['rows']:
        if row.get('saved'):
            y = features(Path(row['saved']), row['target'])
            found[Path(row['saved']).parent.name] = dict(target=row['target'], saved=row['saved'], guess=round(float(tell(b, np.array([y]))[0]), 3), features=[round(value, 3) for value in y])
OUT.write_text(json.dumps(found, indent=0))
print(len(found), 'made; guess 0/25/50/75/100%', np.percentile([row['guess'] for row in found.values()], [0, 25, 50, 75, 100]).round(2) if found else '')
