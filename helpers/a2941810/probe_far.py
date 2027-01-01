"""Can the DISTANCE to the told piece be read from the model's inside (262ce8a1, Jan 1 02:52Z)? The same small reader as in probe_where.py / probe_mask.py, on piles it has not seen, one number out: the depth the model itself is taught, from the camera along its axis to the piece's own origin.
States, piece 50-140 mm away and its box told: approaching = decisions of loop-1's plays before the first closing (at most 10 a play); standing = the mined standing hands (mine-mine-*.pkl).
Every reader also gets joints and told box (the piece first). Rows:
  nothing        only these
  mask area      and how many pixels the model's OWN mask marks, one number
  mask lie       the mask as eight numbers
  outline        the true piece's surface points as they fall on the picture
  outline+size   the same and the piece's three real extents: the ceiling
  encoder        the encoder's outputs at the 64 patches the model's mask marks most
  joined         what enters the language model, at the 16 places the mask marks most (each place 4 x 4 patches) or all if fewer
  language, read K   the language model's end and the values of layer K that the action part reads, all places
  model alone    the model's own depth answer with nothing but noise for the plan (no reader)
  model + plan   the same with its own plan, as in the plays
WHAT COUNTS, fixed before running (Jan 1 02:58Z). Measure: share of states within 6 mm (a grasp's tolerance), all states, unseen piles; beside it the typical error, the slope and the error beyond 90 mm.
  If the ceiling is not at least 10 points above "nothing", this check can say nothing.
  A place HAS the distance if it closes at least half of the way from "nothing" to the ceiling; it has NOT if it closes less than a fifth; between: undecided.
  Encoder has it, "read" has it not: lost on the frozen way. "read" has it and the model alone is not as good as its reader (5 points or more below): the lessons do not use it, lessons can help. No place has it: lessons alone may not be enough.
usage: probe_far.py prepare (CPU) | features WEIGHTS (GPU) | fit WEIGHTS [EPOCHS]"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

import probe_where as w
from probe_where import b, label

W = Path(__file__).parent
OUT, STATES, SIZE, LAYERS = W / 'probe-far', W / 'probe-far/states.pkl', 16, (3, 7, 11, 15)
LOW, HIGH = 50., 140.
KEYS = 'nothing', 'mask area', 'mask lie', 'outline', 'outline+size', 'encoder', 'joined', 'language', *(f'read {k}' for k in LAYERS)


def piece(t, own, pose, links, rig, count=128):
    """The points of the piece on the picture, its extents (mm), its origin's depth (mm)."""
    from scipy.spatial.transform import Rotation
    from so101.arm_planner import surface_points
    from so101.control_model.seen_command import FOCAL, HEIGHT, WIDTH, camera_frame
    cloud = np.asarray(surface_points(t.pile.part_bytes[own]), float)
    extent = np.sort(np.ptp(cloud, axis=0)) * 1e3
    cloud = cloud[np.random.default_rng(0).choice(len(cloud), count, replace=len(cloud) < count)]
    origin, axes = camera_frame(links[rig['link']], rig)
    at = (Rotation.from_quat(np.roll(pose[3:], -1)).apply(cloud) + pose[:3] - origin) @ axes
    return (at[:, :2] / np.maximum(at[:, 2:], 1e-3) * FOCAL + [WIDTH / 2, HEIGHT / 2]).astype(np.float32), extent.astype(np.float32), 1e3 * float((pose[:3] - origin) @ axes[:, 2])


def prepare():
    from so101.control_model.seen_scene import wrist_rig
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    from so101.trajectory_data import load_trajectory
    OUT.mkdir(exist_ok=True)
    rig, rows, loop, rng = wrist_rig(), [], b.P / 'loop/plays', np.random.default_rng(0)
    data = b.P / 'other-commands/rl-starts-1/data/trajectories'

    def add(kind, pile, sample, t, own, pose, links, attempt):
        first = list(map(str, sample['roles'])).index('object')
        if sample['entity_box'][first][7] < .5:  # No box told: the piece was not in view.
            return
        points, extent, depth = piece(t, own, pose, links, rig)
        if LOW <= depth <= HIGH:
            order = [first, *(i for i in range(len(sample['entity_box'])) if i != first)]
            side = np.r_[np.ravel(sample['history_state'][-1]), np.ravel(np.asarray(sample['entity_box'])[order])].astype(np.float32)
            rows.append(dict(kind=kind, pile=pile, sample=sample, first=first, points=points, extent=extent, depth=depth, side=side, attempt=attempt))
    for line in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines()):
        if line['command'] not in ('place', 'grasp'):
            continue
        with np.load(loop / 'motion' / f"{line['attempt']}.npz") as z:
            at, body, links, told = z['time_s'], z['body_poses_xyz_wxyz'][:, line['target']], z['arm_poses_xyz_wxyz'], z['requested_joint_targets_rad'][:, 5]
        with np.load(loop / 'decisions' / f"{line['attempt']}.npz") as z:
            d = {k: z[k] for k in ('time_s', 'seed', 'roles', 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
        shut = next((k * .002 for k in np.flatnonzero((told[1:] < -.1) & (told[:-1] >= -.1)) + 1 if k * .002 > d['time_s'][0]), at[-1])
        t, good = load_trajectory(data / line['trajectory']), np.flatnonzero(d['time_s'] < shut)
        before = len(rows)
        for n in rng.permutation(good):
            if len(rows) - before == 10:
                break
            f, c = int(abs(at - d['time_s'][n]).argmin()), len(d['entity_box'][n])
            sample = {k: d[k][n].copy() for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
            sample.update(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(c, np.float32), entity_depth_valid=np.zeros(c, bool), entity_camera_position=np.zeros((c, 3), np.float32), task=TASK_PROMPTS[line['command']], roles=[str(r) for r in d['roles'][n]])
            add('approaching', line['trajectory'].split('/')[0], sample, t, line['target'], body[f].astype(float), links[f].astype(float), line['attempt'])
    print(len(rows), 'approaching', flush=True)
    for file in [*(f'mine-mine-stand-mass-{k}.pkl' for k in ('1b', 2, 3, 4, 5, 6, 7, 8)), 'mine-mine-fresh-stand-1.pkl', 'mine-mine-fresh-stand-2.pkl']:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        for r in pickle.loads((W / file).read_bytes()):
            t = load_trajectory(folder / r['id'])
            own, links = t.command['target_index'], np.asarray(t['arm_poses_xyz_wxyz'])
            add('standing', r['id'].split('/')[0], dict(r['sample']), t, own, np.asarray(t['body_poses_xyz_wxyz'][r['frame']], float)[own], links.reshape(len(links), -1, 7)[r['frame']].astype(float), r['id'])
    STATES.write_bytes(pickle.dumps(rows))
    for kind in ('approaching', 'standing'):
        own = [r for r in rows if r['kind'] == kind]
        print('READY', kind, len(own), 'states', len({r['pile'] for r in own}), 'piles; mm', np.percentile([r['depth'] for r in own], [5, 25, 50, 75, 95]).round(), flush=True)


def features(weights):
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from so101.control_model.mask_head import attach_mask_head
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    rows, name = pickle.loads(STATES.read_bytes()), label(weights)
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    policy, batch = loaded[0].float().eval(), BatchPolicy(loaded, sizes=(SIZE,))
    attach_mask_head(policy, torch.load(b.ROOT / 'outputs' / weights / 'mask_head.pt', map_location='cpu', weights_only=True))
    model, draw, shape = policy.model, torch.Generator().manual_seed(0), (policy.config.chunk_size, policy.config.max_action_dim)
    net, now, out, used = model.vlm_with_expert.get_vlm_model(), {}, {key: [] for key in KEYS[1:]}, None
    alone, planned, kept = [], [], {key: [] for key in ('language', *(f'read {k}' for k in LAYERS))}
    put = lambda key: lambda module, i, o: now.__setitem__(key, (o[0] if isinstance(o, tuple) else getattr(o, 'last_hidden_state', o)).detach())
    hooks = [net.vision_model.register_forward_hook(put('encoder')), net.connector.register_forward_hook(put('joined'))]
    began, (ys, xs) = time.time(), np.mgrid[:96, :128]
    with torch.no_grad():
        for low in range(0, len(rows), SIZE):
            own = rows[low:low + SIZE]
            some = [dict(r['sample']) for r in own]
            some += some[-1:] * (SIZE - len(own))
            seen, line, first = batch.observation(some), np.arange(len(own)), np.array([r['first'] for r in own])
            prefix, pad, attention, _ = model._prefix_with_entities(*seen)
            encoder, joined = now['encoder'].half().cpu().numpy(), now['joined'].half().cpu().numpy()
            (end, _), cache = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
            there = pad.any(0).cpu().numpy()
            used = there if used is None else used | there
            kept['language'].append((end * pad[..., None]).half().cpu().numpy())
            for k in LAYERS:
                kept[f'read {k}'].append((cache.layers[k].values.transpose(1, 2).flatten(2) * pad[..., None]).half().cpu().numpy())
            noise = torch.randn((SIZE, *shape), generator=draw).to('mps')
            found = model.forward_entity(*seen[:5], torch.zeros_like(noise), *seen[5:], noise=noise, time=torch.ones(SIZE, device='mps'))
            chance = found[5].float().sigmoid().cpu().numpy()
            alone += (1e3 * found[2].exp()[:, :3].mean(1)).cpu().numpy()[line, first].tolist()
            planned += (1e3 * model.sample_actions_entity(*seen, noise=noise)[2].exp()[:, :3].mean(1)).cpu().numpy()[line, first].tolist()
            for i, r in enumerate(own):
                p = chance[i]
                marked = p > .5 if (p > .5).sum() >= 8 else p >= np.sort(p, axis=None)[-8]
                x, y = xs[marked], ys[marked]
                far, axes = np.linalg.eigh(np.cov(np.c_[x, y].T * 2.5) + np.eye(2))
                turn = np.arctan2(axes[1, 1], axes[0, 1])
                out['mask area'].append([[marked.sum() ** .5]])
                out['mask lie'].append([[x.mean() * 2.5, y.mean() * 2.5, marked.sum() ** .5, *far ** .5, np.cos(2 * turn), np.sin(2 * turn), 1 - (far[0] / far[1]) ** .5]])
                share = p.reshape(24, 4, 32, 4).mean((1, 3))
                best = np.sort(np.argsort(share.ravel())[-64:])
                out['encoder'].append(np.c_[encoder[i][best + 8 * 32] if len(encoder[i]) == 40 * 32 or len(encoder[i]) == 1024 else encoder[i][best], np.repeat(np.c_[best % 32, best // 32, share.ravel()[best]], 16, 1)])
                side = int(round(len(joined[i]) ** .5))  # A square of places over the padded picture; the picture itself fills its lower three quarters.
                step, whole = 32 // side, np.zeros((32, 32))
                whole[8:] = share
                coarse = whole.reshape(side, step, side, step).mean((1, 3)).ravel()
                best = np.sort(np.argsort(coarse)[-min(16, side * side):])
                out['joined'].append(np.c_[joined[i][best], np.repeat(np.c_[best % side, best // side, coarse[best]], 16, 1)])
                flat = np.concatenate([r['points'], r['points'] - r['points'].mean(0)], 1)
                out['outline'].append(flat)
                out['outline+size'].append(np.c_[flat, np.repeat(r['extent'][None], len(flat), 0)])
            if low == 0:
                print('encoder', encoder.shape, 'joined', joined.shape, 'language', kept['language'][0].shape, 'mask', chance.shape, flush=True)
    for hook in hooks:
        hook.remove()
    for key, value in kept.items():
        out[key] = np.concatenate(value)[:len(rows)][:, used]
    for key, value in out.items():
        value = np.asarray(value, np.float32 if key.startswith(('mask', 'outline')) else np.float16)
        assert len(value) == len(rows) and np.isfinite(value).all(), key
        np.save(OUT / f'{name}-{key.replace(" ", "")}.npy', value)
    np.savez(OUT / f'{name}-about.npz', alone=alone, planned=planned, **{k: np.array([r[k] for r in rows]) for k in ('kind', 'pile', 'depth', 'side', 'attempt')})
    print('FEATURES', len(rows), 'states', round((time.time() - began) / len(rows), 3), 's each', flush=True)


def told(key, said, about):
    depth, kind, piles = about['depth'], about['kind'], about['pile']
    close, rng = abs(said - depth) < 6, np.random.default_rng(0)
    each = [np.flatnonzero(piles == p) for p in sorted(set(piles))]
    span = np.percentile([close[np.concatenate([each[k] for k in rng.integers(len(each), size=len(each))])].mean() for _ in range(1000)], [2.5, 97.5])
    parts = []
    for name, k in (('all', depth > 0), ('approaching', kind == 'approaching'), ('standing', kind == 'standing'), ('over 90 mm', depth > 90)):
        parts.append(f'{name}: within 6 mm {close[k].mean():.0%}, typical {np.median(abs(said - depth)[k]):.1f} mm, error {np.median((said - depth)[k]):+.1f}, slope {np.polyfit(depth[k], said[k], 1)[0]:.2f}')
    print(f'{key:13} {close.mean():.0%} ({span[0]:.0%} to {span[1]:.0%}) | ' + ' | '.join(parts), flush=True)


def fit(weights, epochs=20):
    name, device = label(weights), os.environ.get('READER_ON', 'mps')
    about = np.load(OUT / f'{name}-about.npz')
    side, piles, depth = torch.tensor(about['side']), about['pile'], torch.tensor(about['depth'], dtype=torch.float32)
    fold, side = np.array([int(hashlib.sha256(f'probe {p}'.encode()).hexdigest(), 16) % 5 for p in piles]), (side - side.mean(0)) / (side.std(0) + 1e-3)
    print(len(piles), 'states', len(set(piles)), 'piles', flush=True)
    told('always same', np.full(len(piles), np.median(about['depth'])), about)
    told('model alone', about['alone'], about)
    told('model + plan', about['planned'], about)
    for key in KEYS:
        seen = torch.zeros(len(piles), 1, 1) if key == 'nothing' else torch.tensor(np.load(OUT / f'{name}-{key.replace(" ", "")}.npy'))
        seen, guessed = seen.to(device), np.zeros(len(piles))
        for held in range(5):
            train, test = np.flatnonzero(fold != held), np.flatnonzero(fold == held)
            some = seen[torch.tensor(train[::4], device=device)].float()
            middle, spread = some.mean((0, 1)), some.std((0, 1)) + 1e-4
            torch.manual_seed(held)
            net, pick = w.Reader(side.shape[1], seen.shape[1], seen.shape[2]), np.random.default_rng(held)
            net.out[-1] = torch.nn.Linear(net.size, 1)
            net, steps = net.to(device), max(epochs * len(train) // 64, 300)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            course = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
            ask = lambda i: net(side[i].to(device), (seen[torch.tensor(i, device=device)].float() - middle) / spread)[:, 0] * 20 + 85
            for _ in range(steps):
                i = np.sort(pick.choice(train, 64, replace=False))
                loss = torch.nn.functional.smooth_l1_loss(ask(i) / 10, depth[i].to(device) / 10, beta=.3)
                opt.zero_grad(), loss.backward(), opt.step(), course.step()
            net.eval()
            with torch.no_grad():
                for low in range(0, len(test), 128):
                    guessed[test[low:low + 128]] = ask(test[low:low + 128]).cpu().numpy()
        np.save(OUT / f'{name}-said-{key.replace(" ", "")}.npy', guessed)
        told(key, guessed, about)
    print('FAR READ', weights, flush=True)


if __name__ == '__main__':
    dict(prepare=prepare, features=features, fit=lambda name, *n: fit(name, *map(int, n)))[sys.argv[1]](*sys.argv[2:])
