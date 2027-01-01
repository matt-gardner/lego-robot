"""Could the piece's height be known instead of assumed? The told directions from several places of the hand to a piece lying still cross at its middle (262ce8a1, Dec 30: standing pieces; note only, nothing built). CPU.
Height from the frames BEFORE the piece first moves (kept afterwards) or from those since it last moved; then the offset piece -> goal as in told_offset.py. "wrong": one turn of the camera's mounting for a whole recording, unknown to the calculation, the same for piece and goal.
usage: told_height.py"""
import json

import numpy as np

import told_offset as o
import push_panel as p
from so101.control_model.seen_command import camera_frame, middle_of
from so101.control_model.seen_scene import wrist_rig
from so101.corrections import decision_frame
from so101.trajectory_data import load_trajectory
from so101.wrist_renderer import PartLibrary

import mitsuba as mi
mi.set_variant('metal_ad_rgb')  # The part library wants one; nothing is rendered.
rig, library, STILL = wrist_rig(), PartLibrary(), .0005


def cross(origins, rays):
    """The point nearest to all rays, and how far the hand's places lie apart as seen from it, degrees."""
    away = np.eye(3) - rays[:, :, None] * rays[:, None]
    point = np.linalg.solve(away.sum(0), (away @ origins[:, :, None]).sum(0)[:, 0])
    return point, float(np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1)).max()))


def rows_of(t, f, goal, group):
    own = t.command['target_index']
    hull = library.hull(t.parts[own])
    bodies, links = np.asarray(t['body_poses_xyz_wxyz'], float)[:, own], np.asarray(t['arm_poses_xyz_wxyz'])
    links = links.reshape(len(links), -1, 7)[:, rig['link']]
    middles = np.array([middle_of(b, (hull.min(0) + hull.max(0)) / 2) for b in bodies[:f + 1]])
    frames = [camera_frame(link, rig) for link in links[:f + 1]]
    origins, axes = np.array([a for a, _ in frames]), np.array([a for _, a in frames])
    first = np.flatnonzero(np.linalg.norm(middles - middles[0], axis=1) > STILL)
    since = np.flatnonzero(np.linalg.norm(middles - middles[f], axis=1) > STILL)
    return dict(group=group, origins=origins, axes=axes, middles=middles, f=f, goal=np.array([*np.asarray(goal, float)[:2], o.TABLE]), height=1000 * float(middles[f, 2] - o.TABLE),
                before=slice(0, int(first[0]) if len(first) else f + 1), since=slice(int(since[-1]) + 1 if len(since) else 0, f + 1))


def told(s, turn):
    d = np.einsum('nji,nj->ni', s['axes'], s['middles'] - s['origins'])
    g = s['axes'][s['f']].T @ (s['goal'] - s['origins'][s['f']])
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.einsum('nij,nj->ni', s['axes'], d @ turn.T), s['axes'][s['f']] @ (turn @ (g / np.linalg.norm(g)))


def measure(s, which, turn):
    rays, goal_ray = told(s, turn)
    height, angle = .003, 0.
    if which != 'assumed 3 mm':
        part = s[which]
        if part.stop - part.start >= 2:
            point, angle = cross(s['origins'][part], rays[part])
            if angle >= 5:  # Else the crossing says nothing: stay with the assumption.
                height = float(np.clip(point[2] - o.TABLE, .001, .08))
    here = s['origins'][s['f']]
    at = [here + (z - here[2]) / ray[2] * ray for z, ray in ((o.TABLE + height, rays[s['f']]), (o.TABLE, goal_ray))]
    return 1000 * float(np.linalg.norm((at[1] - at[0])[:2] - (s['goal'] - s['middles'][s['f']])[:2])), abs(1000 * height - s['height']), angle


if __name__ == '__main__':
    import pickle
    from scipy.spatial.transform import Rotation

    states, panel = [], pickle.loads(p.FILE.read_bytes())
    for r in panel:
        if r['state'] == 'done':
            t = load_trajectory(p.ROOT / 'data/trajectories' / r['id'])
            states.append(rows_of(t, r['frame'], t.command['goal_xy'], 'panel, ' + r['moment']))
    where = {}
    for f in o.P.glob('*/trajectories/pile_*/traj_*'):
        where.setdefault(f'{f.parent.name}/{f.name}', f)
    for batch in (1, 2, 3):
        for r in json.loads((o.P / f'two-goals-batch-{batch}/pairs.json').read_text()):
            if 'second' in r:
                t = load_trajectory(where['/'.join(r['second'].split('/')[-2:])])
                states.append(rows_of(t, decision_frame(t), t.command['goal_xy'], 'two goals'))
    print(len(states), 'states, one goal each')
    draw = np.random.default_rng(0)
    turns = [Rotation.from_rotvec(np.radians(v)).as_matrix() for v in draw.normal(size=(len(states), 3))]
    for degrees in (0., .5, 1.):
        print(f'--- camera mounted {degrees} degrees wrong about each axis')
        for which in ('assumed 3 mm', 'before', 'since'):
            found = np.array([measure(s, which, Rotation.from_rotvec(degrees * Rotation.from_matrix(turn).as_rotvec()).as_matrix()) for s, turn in zip(states, turns)])
            for name, own in (('all', [True] * len(states)), ('under 6 mm', [s['height'] < 6 for s in states]), ('6-15 mm', [6 <= s['height'] < 15 for s in states]), ('over 15 mm', [s['height'] >= 15 for s in states])):
                part = found[np.array(own)]
                print(f"{which:13s} {name:11s} {len(part):4d} | offset off by median {np.median(part[:, 0]):5.1f}, 90% {np.percentile(part[:, 0], 90):5.1f}, worst {part[:, 0].max():5.1f} mm | height off by median {np.median(part[:, 1]):5.1f}, 90% {np.percentile(part[:, 1], 90):5.1f} | crossing used in {100 * (part[:, 2] >= 5).mean():.0f}%")
