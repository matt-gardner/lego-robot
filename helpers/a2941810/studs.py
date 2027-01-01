"""Are studs and tubes used for the distance (Matt, Jan 1 ~03:40Z: "easily recoverable from the size of the studs or the tubes")? CPU only. Every stud and tube of the told piece comes from its LDraw file (the same geometry that is drawn).
A stud counts as visible if it turns its top toward the camera, lies inside the picture and, for standing hands, inside the piece's TRUE visible pixels; a tube if its opening does.
Split, fixed before running: none / 1-3 / 4 and more, and by how many pixels the 8 mm grid measures there (foreshortening left out). If the model is not clearly better WITH studs at equal true distance (5 points within 6 mm), it does not use them.
usage: studs.py find | split NAME-OF-WEIGHTS"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import probe_far as f
from probe_where import b

W, OUT = Path(__file__).parent, f.OUT
BELOW = ('stud3', 'stud4', 'stud12', 'stud16', 'stud8', 'stud11')  # Tubes and pins on the underside.


class Studs:
    def __init__(self):
        import os
        import zipfile
        from so101.live_dense_photo import DEFAULT_LDRAW
        self.z = zipfile.ZipFile(Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW)) / 'complete.zip')
        self.names, self.cache = {n.lower().removeprefix('ldraw/'): n for n in self.z.namelist()}, {}

    def of(self, name):
        """[(below, place [3], up [3])] in the file's own units: y points down, a stud's top lies 4 above its foot."""
        name = name.replace('\\', '/').lower()
        stem = name.rsplit('/', 1)[-1].removesuffix('.dat')
        if stem.startswith('stud') and not stem.startswith('stud-'):
            return [(stem.startswith(BELOW), np.array([0., -4., 0.]) if not stem.startswith(BELOW) else np.zeros(3), np.array([0., -1., 0.]))]
        key = next((k for k in ('parts/' + name, 'p/' + name, name) if k in self.names), None)
        if key is None:
            return []
        if key not in self.cache:
            found = []
            for line in self.z.read(self.names[key]).decode('utf-8-sig', errors='replace').splitlines():
                w = line.split()
                if w[:1] == ['1']:
                    h = np.array(w[2:14], float)
                    m = h[3:].reshape(3, 3)
                    found += [(below, m @ at + h[:3], m @ up) for below, at, up in self.of(' '.join(w[14:]))]
            self.cache[key] = found
        return self.cache[key]

    def part(self, part):
        turn, unit = np.asarray(part['frame']['ldraw_to_body'], float), part['frame']['metres_per_ldu']
        found = self.of(part['part_id'] + '.dat')
        up = np.array([turn @ u for _, _, u in found]).reshape(-1, 3)
        if len(up):  # Tubes are often drawn mirrored: their opening is always the piece's underside, the body's -z.
            up[np.array([x for x, _, _ in found], bool)] = [0, 0, 1]
        return np.array([x for x, _, _ in found], bool), np.array([turn @ p * unit for _, p, _ in found]).reshape(-1, 3), up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)


def find():
    from scipy.spatial.transform import Rotation
    from so101.control_model.seen_command import FOCAL, camera_frame
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import load_trajectory
    rows, studs, rig, loop = pickle.loads(f.STATES.read_bytes()), Studs(), wrist_rig(), b.P / 'loop/plays'
    files = ['mine-mine-fresh-stand-1.pkl', 'mine-mine-fresh-stand-2.pkl', 'mine-mine-stand-mass-1b.pkl', *(f'mine-mine-stand-mass-{k}.pkl' for k in range(2, 9))]  # As `ls` named them to probe_where.py.
    order, where = [], {}
    for file in files:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        for r in pickle.loads((W / file).read_bytes()):
            where[r['id']] = folder, r['frame'], len(order)
            order.append(r['id'])
    assert len(set(order)) == len(order)
    z = np.load(W / 'probe-where/visible-0.npz')
    masks = np.unpackbits(z['masks'], axis=-1)[np.argsort(z['index'])].astype(bool)
    lines = {x['attempt']: x for x in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines())}
    data, out = b.P / 'other-commands/rl-starts-1/data/trajectories', []
    for r in rows:
        if r['kind'] == 'standing':
            folder, frame, i = where[r['attempt']]
            t, mask = load_trajectory(folder / r['attempt']), masks[i]
            own, links = t.command['target_index'], np.asarray(t['arm_poses_xyz_wxyz'])
            pose, link = np.asarray(t['body_poses_xyz_wxyz'][frame], float)[own], links.reshape(len(links), -1, 7)[frame]
        else:  # Which decision it was is found again by its picture's own history of joints.
            line, mask = lines[r['attempt']], None
            t, own = load_trajectory(data / line['trajectory']), line['target']
            with np.load(loop / 'decisions' / f"{r['attempt']}.npz") as d:
                n = int(np.abs(d['history_state'].reshape(len(d['time_s']), -1) - np.ravel(r['sample']['history_state'])).max(1).argmin())
                at = d['time_s'][n]
            with np.load(loop / 'motion' / f"{r['attempt']}.npz") as m:
                k = int(abs(m['time_s'] - at).argmin())
                pose, link = m['body_poses_xyz_wxyz'][k, own].astype(float), m['arm_poses_xyz_wxyz'][k].astype(float)
        below, at, up = studs.part(t.parts[own])
        origin, axes = camera_frame(link[rig['link']], rig)
        depth = 1e3 * float((pose[:3] - origin) @ axes[:, 2])
        assert abs(depth - r['depth']) < .5, (r['attempt'], depth, r['depth'])
        turn = Rotation.from_quat(np.roll(pose[3:], -1))
        at, up = turn.apply(at) + pose[:3] if len(at) else at, turn.apply(up) if len(up) else up
        seen = (at - origin) @ axes
        ways = (origin - at) / np.maximum(np.linalg.norm(origin - at, axis=1, keepdims=True), 1e-9)
        facing = (up * ways).sum(1)
        with np.errstate(all='ignore'):
            px = seen[:, :2] / seen[:, 2:] * FOCAL + [160, 120]
        good = (seen[:, 2] > .02) & (px >= 0).all(1) & (px[:, 0] < 320) & (px[:, 1] < 240) & np.where(below, facing < -.3, facing > .1)
        if mask is not None:
            x, y = np.nan_to_num(px, nan=0, posinf=0, neginf=0).clip([0, 0], [319, 239]).astype(int).T
            good &= mask[y, x]
        out.append([int((good & ~below).sum()), int((good & below).sum()), int((~below).sum()), int(below.sum()), 8e-3 * FOCAL / np.median(seen[good, 2]) if good.any() else 8 * FOCAL / r['depth'], -1 if mask is None else int(mask.sum())])
    np.save(OUT / 'studs.npy', np.array(out, float))
    out = np.array(out, float)
    print('FOCAL', FOCAL, 'pixels of 320 x 240; 8 mm at 70, 90, 110, 130 mm:', [round(8 * FOCAL / d, 1) for d in (70, 90, 110, 130)], '; x 1.6 in the 512 picture of the encoder:', [round(8 * FOCAL / d * 1.6, 1) for d in (70, 90, 110, 130)], '; patches of 16:', [round(8 * FOCAL / d / 10, 2) for d in (70, 90, 110, 130)])
    print('pieces without any stud', np.mean(out[:, 2] == 0).round(2), '; states with visible studs', np.mean(out[:, 0] > 0).round(2), 'tubes', np.mean(out[:, 1] > 0).round(2), 'neither', np.mean(out[:, 0] + out[:, 1] == 0).round(2))


def split(name):
    about, s = np.load(OUT / f'{name}-about.npz'), np.load(OUT / 'studs.npy')
    depth, kind, piles, many = about['depth'], about['kind'], about['pile'], s[:, 0] + s[:, 1]
    said = {'model alone': about['alone'], 'model + plan': about['planned'], **{k: np.load(OUT / f'{name}-said-{k.replace(" ", "")}.npy') for k in ('nothing', 'encoder', 'language', 'read 3', 'outline+size')}}
    rng = np.random.default_rng(0)
    bins = np.digitize(depth, [65, 75, 85, 95, 110])

    def even(k, other):
        """Weights that give this group the other's spread of true distances."""
        w = np.zeros(len(depth))
        for x in range(6):
            a, c = (k & (bins == x)).sum(), (other & (bins == x)).sum()
            w[k & (bins == x)] = c / a if a else 0
        return w
    for title, own in (('standing (true visibility)', kind == 'standing'), ('approaching (hidden studs count too)', kind == 'approaching'), ('standing, over 85 mm', (kind == 'standing') & (depth > 85)), ('approaching, over 90 mm', (kind == 'approaching') & (depth > 90))):
        print(f'\n{title}: {own.sum()}')
        groups = {'none': own & (many == 0), '1-3': own & (many > 0) & (many < 4), '4 and more': own & (many >= 4)}
        for g, k in groups.items():
            if k.sum() > 20:
                print(f'  {g:10} {k.sum():4} states, {np.median(depth[k]):.0f} mm | ' + ' | '.join(f'{n} {np.mean(abs(v - depth)[k] < 6):.0%} ({np.median(abs(v - depth)[k]):.1f})' for n, v in said.items()))
        a, c = own & (many > 0), own & (many == 0)
        if c.sum() > 20:
            wa, wc, names = even(a, own), even(c, own), np.unique(piles)
            each = [np.flatnonzero(piles == p) for p in names]
            pick = [np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))]) for _ in range(500)]
            for n, v in said.items():
                hit = (abs(v - depth) < 6).astype(float)
                gap = lambda i: 100 * (np.average(hit[i], weights=wa[i] + 1e-12) - np.average(hit[i], weights=wc[i] + 1e-12))
                print(f'     with studs minus without, at equal distance, {n}: {gap(np.arange(len(hit))):+.0f} points ({np.percentile([gap(i) for i in pick], 2.5):+.0f} to {np.percentile([gap(i) for i in pick], 97.5):+.0f})')


if __name__ == '__main__':
    dict(find=find, split=split)[sys.argv[1]](*sys.argv[2:])
