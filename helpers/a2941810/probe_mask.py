"""Is the needed turn in what the model itself marks as the told piece (coordinator, Dec 31 22:50Z)? The same reader, states and splits as probe_where.py, but given
  mask points    128 pixels drawn from the model's OWN predicted mask, as the true reader gets 128 points of the true piece
  mask lie       the same mask as eight numbers: middle, size, long side's direction and length
  mask patches   the encoder's outputs at the 64 patches the mask marks most, with where they are
  outline        the true piece's points as they fall on the picture, no distance: the best any outline can do
  outline+far    the same and the piece's true distance, one number
The mask head is asked as in training, but with nothing but noise for the action (time 1), so nothing of the right answer goes in.
WHAT COUNTS, fixed before running. Turn right on unseen piles: floor "nothing" 29%, ceiling "true" 50%.
  a mask row at 39.5% or more: the turn IS there, in the model's own mask, and the action part does not use it: lessons/dose, not the frozen part (case a).
  every mask row at 34% or less and "outline" at 39.5% or more: the model's mask is too coarse for it, or its own errors spoil it.
  "outline" at 34% or less as well: the turn needs more than the outline (height, distance, neighbours); "outline+far" then says whether one distance is enough.
  between: undecided, said so.
usage: probe_mask.py features WEIGHTS PKL...  |  probe_mask.py fit WEIGHTS [EPOCHS]"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

import probe_where as w
from probe_where import OUT, SIZE, b, label

KEYS = 'mask points', 'mask lie', 'mask patches', 'outline', 'outline+far'


def seen_points(row, folder, count=128):
    """[count, 2] pixels of 320 x 240 and the points' distance in cm along the line of sight."""
    from so101.arm_planner import surface_points
    from so101.control_model.seen_command import FOCAL, HEIGHT, WIDTH, camera_frame
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import load_trajectory
    from scipy.spatial.transform import Rotation
    t, rig, frame = load_trajectory(folder / row['id']), wrist_rig(), row['frame']
    own = t.command['target_index']
    pose, cloud = np.asarray(t['body_poses_xyz_wxyz'][frame], float)[own], np.asarray(surface_points(t.pile.part_bytes[own]), float)
    cloud = cloud[np.random.default_rng(0).choice(len(cloud), count, replace=len(cloud) < count)]
    links = np.asarray(t['arm_poses_xyz_wxyz'])
    origin, axes = camera_frame(links.reshape(len(links), -1, 7)[frame][rig['link']], rig)
    at = (Rotation.from_quat(np.roll(pose[3:], -1)).apply(cloud) + pose[:3] - origin) @ axes
    return np.c_[at[:, :2] / at[:, 2:] * FOCAL + [WIDTH / 2, HEIGHT / 2], 100 * at[:, 2]]


def beside(points):
    """Where the points are, and where they are seen from their middle."""
    return np.concatenate([points, points - points.mean(-2, keepdims=True)], -1)


def features(weights, files):
    from so101.control_model.mask_head import attach_mask_head
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    rows = []
    for file in files:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        rows += [dict(r, points=seen_points(r, folder)) for r in pickle.loads(Path(file).read_bytes())]
    about = np.load(OUT / f'{label(weights)}-about.npz')
    assert [r['id'].split('/')[0] for r in rows] == about['pile'].tolist()
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    policy, batch = loaded[0].float().eval(), BatchPolicy(loaded, sizes=(SIZE,))
    attach_mask_head(policy, torch.load(b.ROOT / 'outputs' / weights / 'mask_head.pt', map_location='cpu', weights_only=True))
    model, chances, draw = policy.model, [], torch.Generator().manual_seed(0)
    shape = policy.config.chunk_size, policy.config.max_action_dim
    with torch.no_grad():
        for low in range(0, len(rows), SIZE):
            some = [dict(r['sample']) for r in rows[low:low + SIZE]]
            real = len(some)
            some += some[-1:] * (SIZE - real)
            seen = batch.observation(some)
            noise = torch.randn((SIZE, *shape), generator=draw).to('mps')
            found = model.forward_entity(*seen[:5], torch.zeros_like(noise), *seen[5:], noise=noise, time=torch.ones(SIZE, device='mps'))
            chances.append(found[5][:real].float().sigmoid().cpu().numpy())
    chance, points = np.concatenate(chances), np.array([r['points'] for r in rows])
    encoder, rng = np.load(OUT / f'{label(weights)}-encoder.npy', mmap_mode='r'), np.random.default_rng(0)
    out = {key: [] for key in KEYS}
    inside, area = [], []
    ys, xs = np.mgrid[:96, :128]
    for i, p in enumerate(chance):
        marked = p > .5 if (p > .5).sum() >= 8 else p >= np.sort(p, axis=None)[-8]
        x, y = xs[marked], ys[marked]
        area.append(marked.sum())
        k = rng.integers(len(x), size=128)
        own = np.c_[x[k], y[k]] * 2.5 + rng.uniform(0, 2.5, (128, 2))
        out['mask points'].append(beside(own))
        far, axes = np.linalg.eigh(np.cov(np.c_[x, y].T * 2.5) + np.eye(2))
        turn = np.arctan2(axes[1, 1], axes[0, 1])
        out['mask lie'].append([[x.mean() * 2.5, y.mean() * 2.5, marked.sum() ** .5, *far ** .5, np.cos(2 * turn), np.sin(2 * turn), 1 - (far[0] / far[1]) ** .5]])
        share = p.reshape(24, 4, 32, 4).mean((1, 3)).ravel()
        best = np.sort(np.argsort(share)[-64:])
        there = np.c_[best % 32, best // 32, share[best]]
        out['mask patches'].append(np.c_[encoder[i][best + 8 * 32], np.repeat(there, 16, 1)])
        out['outline'].append(beside(points[i, :, :2]))
        out['outline+far'].append(np.c_[beside(points[i, :, :2]), np.full(128, points[i, :, 2].mean())])
        u, v = (points[i, :, :2] / 2.5).astype(int).T
        fits = (u >= 0) & (u < 128) & (v >= 0) & (v < 96)
        inside.append(marked[v[fits], u[fits]].mean() if fits.any() else np.nan)
    for key, value in out.items():
        value = np.array(value, np.float32)
        assert np.isfinite(value).all(), key
        np.save(OUT / f'{label(weights)}-{key.replace(" ", "")}.npy', value.astype(np.float16) if key == 'mask patches' else value)
    np.save(OUT / f'{label(weights)}-chance.npy', chance.astype(np.float16))
    print(f'MASKS {len(rows)}: marked pixels of 96 x 128, median {np.median(area):.0f}; of the true piece\'s points in the picture, hidden ones too, {np.nanmean(inside):.0%} lie in the mask (median {np.nanmedian(inside):.0%})', flush=True)


def visible(weights, epochs=20):
    """The TRUE visible pixels instead of the model's mask, drawn the same way: at the mask's own coarseness, and fine."""
    parts = [np.load(f) for f in sorted(OUT.glob('visible-*.npz'))]
    index = np.concatenate([p['index'] for p in parts])
    whole = np.unpackbits(np.concatenate([p['masks'] for p in parts]), axis=-1)[np.argsort(index)].astype(bool)
    chance = np.load(OUT / f'{label(weights)}-chance.npy').astype(float)
    assert np.array_equal(np.sort(index), np.arange(len(chance))) and whole.shape[1:] == (240, 320), whole.shape
    rng, coarse, fine, same = np.random.default_rng(0), [], [], []
    from so101.control_model.mask_head import mask_target
    small = torch.cat([mask_target(torch.tensor(whole[low:low + 64])) for low in range(0, len(whole), 64)]).numpy()
    print('target of the mask lesson', small.shape, 'highest', small.max(), flush=True)
    for true, part, p in zip(whole, small, chance):
        for marked, step, out in ((part > .5, 2.5, coarse), (true, 1., fine)):
            y, x = np.nonzero(marked if marked.any() else np.ones_like(marked))  # A piece out of sight: anywhere.
            k = rng.integers(len(x), size=128)
            out.append(beside(np.c_[x[k], y[k]] * step + rng.uniform(0, step, (128, 2))))
        a, c = part > .5, p > .5
        same.append((a & c).sum() / max((a | c).sum(), 1))
    print(f'the model\'s mask against the true visible one: overlap (IoU) median {np.median(same):.2f}, below .5 in {np.mean(np.array(same) < .5):.0%}; piece out of sight in {np.mean(~whole.any((1, 2))):.0%}', flush=True)
    np.save(OUT / f'{label(weights)}-same.npy', np.array(same))
    for key, value in (('visible, coarse', coarse), ('visible, fine', fine)):
        np.save(OUT / f'{label(weights)}-{key.replace(" ", "")}.npy', np.array(value, np.float32))
    fit(weights, epochs, ('visible, coarse', 'visible, fine'))


def fit(weights, epochs=20, keys=KEYS):
    import hashlib
    name, about = label(weights), np.load(OUT / f'{label(weights)}-about.npz')
    ways, side, piles = torch.tensor(about['ways']), torch.tensor(about['side']), about['pile']
    fold = np.array([int(hashlib.sha256(f'probe {p}'.encode()).hexdigest(), 16) % 5 for p in piles])
    side = (side - side.mean(0)) / (side.std(0) + 1e-3)
    need = np.linalg.norm(about['ways'][:, 0, 3:], axis=1)
    w.APART = np.array([str(s).startswith('fresh-stand') for s in about['set']])
    for key in keys:
        seen = torch.tensor(np.load(OUT / f'{name}-{key.replace(" ", "")}.npy')).to(os.environ.get('READER_ON', 'mps'))
        w.one_place(seen, side, ways, piles, fold, need, key, 1., epochs, os.environ.get('READER_ON', 'mps'))
    print('MASK READ', json.dumps(list(KEYS)))


if __name__ == '__main__':
    features(sys.argv[2], sys.argv[3:]) if sys.argv[1] == 'features' else (visible if sys.argv[1] == 'visible' else fit)(sys.argv[2], *map(int, sys.argv[3:]))
