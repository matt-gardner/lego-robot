"""For Matt's decision (262ce8a1, Dec 30 21:16Z): the offset piece -> goal along the table, worked out ONLY from the two told directions, the camera's place (joints) and the table's height, the piece's middle taken as a fixed height above the table. How far from the truth, by the piece's real height, and how well it sorts short from done. CPU only, nothing in the model.
usage: told_offset.py [HEIGHT_MM ...]"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import push_panel as p
from so101.control_model.seen_command import camera_frame, middle_of
from so101.control_model.seen_scene import wrist_rig
from so101.corrections import decision_frame
from so101.trajectory_data import load_trajectory
from so101.wrist_renderer import PartLibrary

P, TABLE, FILE = Path(os.environ['LEGO_PLANNER']) / 'other-commands', -.003, p.W / 'told-offset.pkl'


def collect():
    import mitsuba as mi
    mi.set_variant('metal_ad_rgb')  # The part library wants one; nothing is rendered.
    rig, library, states = wrist_rig(), PartLibrary(), []

    def add(t, f, goal, group, says, sample=None):
        own = t.command['target_index']
        hull = library.hull(t.parts[own])
        links = np.asarray(t['arm_poses_xyz_wxyz'])
        origin, axes = camera_frame(links.reshape(len(links), -1, 7)[f, rig['link']], rig)
        body = np.asarray(t['body_poses_xyz_wxyz'][f][own], float)
        middle, goal = middle_of(body, (hull.min(0) + hull.max(0)) / 2), np.array([*np.asarray(goal, float)[:2], TABLE])
        told = [(point - origin) @ axes / np.linalg.norm(point - origin) for point in (middle, goal)]  # As command_numbers makes them.
        states.append(dict(group=group, says=says, pile=t.doc['pile_id'], origin=origin, axes=axes, told=told, true=1000 * (goal - middle)[:2], off=1000 * float(np.linalg.norm(goal[:2] - body[:2])), height=1000 * float(middle[2] - TABLE), away=100 * float(np.linalg.norm(middle - origin)), sample=sample))

    rows = pickle.loads(p.FILE.read_bytes())
    for i in range(0, len(rows), 6):
        t = load_trajectory(p.ROOT / 'data/trajectories' / rows[i]['id'])
        (first, *_), way, _ = p.moments(t)
        short = np.asarray(t['body_poses_xyz_wxyz'])[first, t.command['target_index'], :2] + (.010, .015, .020)[i // 6 % 3] * way
        for r in rows[i:i + 6]:
            add(t, r['frame'], short if r['state'] == 'short' else t.command['goal_xy'], 'panel, ' + r['moment'], r['state'], {k: v for k, v in r['sample'].items() if np.size(v) <= 64})
            assert abs(states[-1]['off'] - r['off_mm']) < .06, (states[-1]['off'], r['off_mm'])
    where = {}
    for f in P.glob('*/trajectories/pile_*/traj_*'):
        where.setdefault(f'{f.parent.name}/{f.name}', f)
    for batch in (1, 2, 3):
        found = json.loads((P / f'two-goals-batch-{batch}/pairs.json').read_text())
        for r in found if isinstance(found, list) else found.values():
            if 'second' in r:
                for key in ('original', 'second'):
                    t = load_trajectory(where['/'.join(r[key].split('/')[-2:])])
                    add(t, decision_frame(t), t.command['goal_xy'], 'two goals', 'short' if key == 'original' else 'done')
    FILE.write_bytes(pickle.dumps(states))
    return states


def offset(s, height, wrong=None):
    rays = [s['axes'] @ (d if wrong is None else d + w) for d, w in zip(s['told'], wrong if wrong is not None else (0, 0))]
    points = [s['origin'] + (z - s['origin'][2]) / ray[2] * ray for ray, z in zip(rays, (TABLE + height / 1000, TABLE))]
    return 1000 * (points[1] - points[0])[:2]


def show(what, own, height, wrong=None):
    found = np.array([offset(s, height, None if wrong is None else wrong[i]) for i, s in enumerate(own)])
    miss = np.linalg.norm(found - [s['true'] for s in own], axis=1)
    size, done = np.linalg.norm(found, axis=1), np.array([s['says'] == 'done' for s in own])
    line = f"{what:34s} {len(own):4d} | off by median {np.median(miss):5.1f}, 90% {np.percentile(miss, 90):5.1f}, worst {miss.max():6.1f} mm"
    if 0 < done.sum() < len(own):
        order = (size[~done][:, None] > size[done][None]).mean()
        cuts = np.unique(size)
        right = [((size <= c) == done).mean() for c in cuts]
        line += f" | sorts {100 * order:5.1f}% | done under 8 mm {100 * (size[done] < 8).mean():5.1f}%, short over 8 mm {100 * (size[~done] >= 8).mean():5.1f}%, best cut {cuts[int(np.argmax(right))]:.1f} mm right {100 * max(right):.1f}%"
    print(line)


if __name__ == '__main__':
    states = pickle.loads(FILE.read_bytes()) if FILE.exists() else collect()
    print({k: np.size(v) for k, v in states[0]['sample'].items()})
    checked = [max(np.abs(np.asarray(v, float).reshape(2, -1)[:, :3] - s['told']).max() for k, v in s['sample'].items() if k == 'seen_command') for s in states if s['sample'] and 'seen_command' in s['sample']]
    print('told directions against the samples, largest difference', max(checked) if checked else 'NOT CHECKED', len(checked))
    heights, groups = np.array([s['height'] for s in states]), list(dict.fromkeys(s['group'] for s in states))
    print('height of the middle over the table, mm', np.percentile(heights, [0, 10, 50, 90, 100]).round(1), '| camera to piece, cm', {g: np.percentile([s['away'] for s in states if s['group'] == g], [0, 50, 100]).round(1).tolist() for g in groups})
    print('true piece to goal, mm', {(g, w): np.percentile([s['off'] for s in states if s['group'] == g and s['says'] == w], [0, 50, 100]).round(1).tolist() for g in groups for w in ('done', 'short')})
    for height in [float(a) for a in sys.argv[1:]] or [3., 5., 8.]:
        print(f'--- piece taken as {height:g} mm above the table')
        show('all', states, height)
        for g in groups:
            show(g, [s for s in states if s['group'] == g], height)
        for low, high in ((0, 4), (4, 6), (6, 9), (9, 15), (15, 99)):
            own = [s for s in states if low <= s['height'] < high]
            if own:
                show(f'middle {low}-{high} mm high', own, height)
    draw = np.random.default_rng(0)
    for degrees in (.5, 1.):
        print(f'--- 5 mm, and each of the two directions wrong by {degrees} degrees a side, separately')
        for g in groups:
            own = [s for s in states if s['group'] == g]
            show(g, own, 5., draw.normal(size=(len(own), 2, 3)) * np.radians(degrees))
