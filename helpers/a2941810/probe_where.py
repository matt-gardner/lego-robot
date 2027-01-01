"""Where does the needed move get lost (coordinator, Dec 31 19:2xZ)? From four places in the model the SAME small reader predicts how the hand must move (three shifts, three turns, seen from the hand) to a grasp the planner accepts, on standing hands of mined sets; tested on piles the reader has not seen.
  nothing   only what every reader gets besides: joints and the told box
  true      the piece as it truly lies, from the hand: how well this reader can do at all with so many states
  encoder   the image encoder's own outputs, all patches
  joined    the same after the connector: what enters the language model
  language  the language model's end, all places
  read K    the values of layer K that the action part reads, all places
Encoder good, language bad: the frozen part loses it. Both bad: the picture part. Both good: the action part or the dose.
usage: probe_where.py features WEIGHTS PKL...     GPU, about .1 s a state -> probe-where/NAME-*.npy
       probe_where.py fit WEIGHTS [EPOCHS]        GPU or CPU, some minutes a place
PKL: files of `byheart.py prepare mine`."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

import byheart as b
import mine as m
from scipy.spatial.transform import Rotation

W = Path(__file__).parent
OUT, LAYERS, SIZE = W / 'probe-where', (3, 7, 11, 15), 16
SHIFT, TURN, MOST = 6., 12., 40  # As mine.py: right is within 6 mm and 12 degrees of an accepted grasp.


def label(weights):
    return weights.replace('/', '-')


def wanted(row, folder):
    """[n, 6]: every accepted grasp as a move from the hand as it stands, mm and degrees; the planner's own first."""
    own = b.change(row['planner'], b.closes(row['planner']))
    grasps = m.accepted(folder, row['id'])
    if grasps is None:
        return own[None]
    b.p.hand(row['planner'][0])
    at, turn = b.p.hand(row['planner'][0]), np.asarray(b.p.robot.frames(row['planner'][0])[4][1])
    other = np.einsum('ij,nik->njk', turn, Rotation.from_quat(grasps[:, [4, 5, 6, 3]]).as_matrix())
    return np.concatenate([own[None], np.c_[1000 * (grasps[:, :3] - at) @ turn, np.degrees(Rotation.from_matrix(other).as_rotvec())]])[:MOST]


def truth(row, folder, count=128):
    """[count, 6]: points on the told piece's own surface as they truly lie, seen from the hand (cm), and where they lie on the piece: the sanity reader (coordinator), no picture."""
    from so101.arm_planner import surface_points
    from so101.trajectory_data import load_trajectory
    t = load_trajectory(folder / row['id'])
    own, pose = t.command['target_index'], np.asarray(t['body_poses_xyz_wxyz'][row['frame']], float)[t.command['target_index']]
    cloud = np.asarray(surface_points(t.pile.part_bytes[own]), float)
    local = cloud[np.random.default_rng(0).choice(len(cloud), count, replace=len(cloud) < count)]
    at, turn = b.p.hand(row['planner'][0]), np.asarray(b.p.robot.frames(row['planner'][0])[4][1])
    world = Rotation.from_quat(np.roll(pose[3:], -1)).apply(local) + pose[:3]
    return np.c_[100 * (world - at) @ turn, 100 * local].astype(np.float32)


def features(weights, files):
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    OUT.mkdir(exist_ok=True)
    rows = []
    for file in files:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        some = pickle.loads(Path(file).read_bytes())
        rows += [dict(r, ways=wanted(r, folder), true=truth(r, folder), set=folder.parent.parent.name) for r in some]
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    model, kept, policy = loaded[0].model, {name: [] for name in ('encoder', 'joined', 'language', *(f'read {k}' for k in LAYERS))}, BatchPolicy(loaded, sizes=(SIZE,))
    net = model.vlm_with_expert.get_vlm_model()
    put = lambda name: lambda module, i, o: kept[name].append((o[0] if isinstance(o, tuple) else getattr(o, 'last_hidden_state', o)).detach().half().cpu().numpy()) and None
    hooks = [net.vision_model.register_forward_hook(put('encoder')), net.connector.register_forward_hook(put('joined'))]
    began, used = time.time(), None
    with torch.no_grad():
        for low in range(0, len(rows), SIZE):
            some = [dict(r['sample']) for r in rows[low:low + SIZE]]
            some += some[-1:] * (SIZE - len(some))
            prefix, pad, attention, _ = model._prefix_with_entities(*policy.observation(some))
            (seen, _), cache = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
            used = pad.any(0).cpu().numpy() if used is None else used | pad.any(0).cpu().numpy()
            kept['language'].append((seen * pad[..., None]).half().cpu().numpy())
            for k in LAYERS:
                values = cache.layers[k].values  # [state, head, place, number]
                kept[f'read {k}'].append((values.transpose(1, 2).flatten(2) * pad[..., None]).half().cpu().numpy())
            if low == 0:
                print({name: (len(v), v[0].shape) for name, v in kept.items()}, flush=True)
    for hook in hooks:
        hook.remove()
    name = label(weights)
    for key, value in kept.items():
        whole = np.concatenate(value)[:len(rows)]
        assert len(value) == int(np.ceil(len(rows) / SIZE)) and np.isfinite(whole).all(), key
        np.save(OUT / f'{name}-{key.replace(" ", "")}.npy', whole if key in ('encoder', 'joined') else whole[:, used])
    np.save(OUT / f'{name}-true.npy', np.array([r['true'] for r in rows], np.float16))
    ways = np.full((len(rows), MOST, 6), np.nan, np.float32)
    for i, r in enumerate(rows):
        ways[i, :len(r['ways'])] = r['ways']
    side = np.array([np.r_[np.ravel(r['sample']['history_state'][-1]), np.ravel(r['sample']['entity_box'])] for r in rows], np.float32)
    np.savez(OUT / f'{name}-about.npz', ways=ways, side=side, pile=np.array([r['id'].split('/')[0] for r in rows]), set=np.array([r['set'] for r in rows]))
    print('FEATURES', len(rows), 'states', len({r['id'].split('/')[0] for r in rows}), 'piles', round((time.time() - began) / len(rows), 3), 's each')


class Reader(torch.nn.Module):
    """Eight questions, made from joints and box, look at all places; the answers and joints and box give the six numbers."""

    def __init__(self, side, places, width, size=128, asks=8):
        super().__init__()
        self.asks, self.size = asks, size
        self.side = torch.nn.Sequential(torch.nn.Linear(side, size), torch.nn.GELU())
        self.take, self.place = torch.nn.Linear(width, size), torch.nn.Parameter(torch.randn(places, size) * .02)
        self.ask, self.look = torch.nn.Linear(size, asks * size), torch.nn.MultiheadAttention(size, 4, dropout=.1, batch_first=True)
        self.out = torch.nn.Sequential(torch.nn.LayerNorm(size * (asks + 1)), torch.nn.Dropout(.2), torch.nn.Linear(size * (asks + 1), size), torch.nn.GELU(), torch.nn.Linear(size, 6))

    def forward(self, side, seen):
        s = self.side(side)
        there = torch.nn.functional.gelu(self.take(seen)) + self.place
        found = self.look(self.ask(s).view(len(s), self.asks, self.size), there, there, need_weights=False)[0]
        return self.out(torch.cat([s, found.flatten(1)], 1))


SCALE, APART = torch.tensor([SHIFT] * 3 + [TURN] * 3), None


def off(out, ways):
    """Per state the (mm, degrees) to the accepted grasp that is nearest, by the larger of both shares; as mine.beside, but the turns subtracted as vectors."""
    apart = out[:, None] - ways
    mm, deg = apart[..., :3].norm(dim=-1), apart[..., 3:].norm(dim=-1)
    worst = torch.maximum(mm / SHIFT, deg / TURN).nan_to_num(1e9)
    best = worst.argmin(1, keepdim=True)
    return mm.gather(1, best)[:, 0], deg.gather(1, best)[:, 0]


def fit(weights, epochs=40):
    name, device = label(weights), 'mps'
    about = np.load(OUT / f'{name}-about.npz')
    ways, side, piles = torch.tensor(about['ways']), torch.tensor(about['side']), about['pile']
    fold = np.array([int(hashlib.sha256(f'probe {p}'.encode()).hexdigest(), 16) % 5 for p in piles])
    side = (side - side.mean(0)) / (side.std(0) + 1e-3)
    need = np.linalg.norm(about['ways'][:, 0, 3:], axis=1)
    print(len(piles), 'states', len(set(piles)), 'piles; turn needed over 10 deg:', int((need > 10).sum()))
    still = off(torch.zeros(len(piles), 6), ways)
    global APART
    APART = np.array([str(s).startswith('fresh-stand') for s in about['set']])  # Never taught to the model itself: counted apart as well (coordinator, Dec 31 21:3xZ).
    print('of these never taught to the model:', int(APART.sum()))
    print(f'{"stay as it stands":10} right {np.mean((still[0].numpy() < SHIFT) & (still[1].numpy() < TURN)):.0%} | median {np.median(still[0]):.1f} mm {np.median(still[1]):.1f} deg')
    for key in ('nothing', 'true', 'encoder', 'joined', 'language', *(f'read {k}' for k in LAYERS)):
        seen = torch.zeros(len(piles), 1, 1, dtype=torch.float16) if key == 'nothing' else torch.tensor(np.load(OUT / f'{name}-{key.replace(" ", "")}.npy'))
        seen = seen.to(device)  # Up to 4 GB for 2,300 states of the encoder.
        for share in (1., .33) if os.environ.get('THIRDS') else (1.,):  # With a third of the piles: does more of them help this reader?
            one_place(seen, side, ways, piles, fold, need, key, share, epochs, device)

    print('READ', label(weights))


def one_place(seen, side, ways, piles, fold, need, key, share, epochs, device, choose=None):
        guessed, taught, began = torch.zeros(len(piles), 6), [], time.time()
        for held in range(5):
            train, test = np.flatnonzero(fold != held), np.flatnonzero(fold == held)
            if share < 1:
                train = np.array([i for i in train if int(hashlib.sha256(f'share {piles[i]}'.encode()).hexdigest(), 16) % 100 < 100 * share])
            if choose:
                train = choose(train)
            some = seen[torch.tensor(train[::4], device=device)].float()
            middle, spread = some.mean((0, 1)), some.std((0, 1)) + 1e-4
            torch.manual_seed(held)
            net, pick = Reader(side.shape[1], seen.shape[1], seen.shape[2]).to(device), np.random.default_rng(held)
            steps = max(epochs * len(train) // 64, 300)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            course = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
            scale = SCALE.to(device)

            def ask(i):
                return net(side[i].to(device), (seen[torch.tensor(i, device=device)].float() - middle) / spread) * scale
            for step in range(steps):
                i = np.sort(pick.choice(train, 64, replace=False))
                apart = torch.nn.functional.smooth_l1_loss(ask(i)[:, None] / scale, ways[i].nan_to_num(1e4).to(device) / scale, reduction='none').sum(-1)
                loss = apart.min(1).values.mean()  # Any accepted grasp is as right.
                opt.zero_grad(), loss.backward(), opt.step(), course.step()
            net.eval()
            with torch.no_grad():
                for low in range(0, len(test), 128):
                    guessed[test[low:low + 128]] = ask(test[low:low + 128]).cpu()
                mm, deg = off(torch.cat([ask(train[low:low + 128]).cpu() for low in range(0, min(len(train), 512), 128)]), ways[train[:512]])
                taught.append(float(((mm < SHIFT) & (deg < TURN)).float().mean()))
        mm, deg = (x.numpy() for x in off(guessed, ways))
        right, turned = (mm < SHIFT) & (deg < TURN), need > 10
        each = [right[piles == p] for p in sorted(set(piles))]
        rng = np.random.default_rng(0)
        range_ = np.percentile([np.concatenate([each[k] for k in rng.integers(len(each), size=len(each))]).mean() for _ in range(1000)], [2.5, 97.5])
        print(f'{key:10} piles used {share:.0%} | right on unseen piles {right.mean():.0%} ({range_[0]:.0%} to {range_[1]:.0%}), turn right {np.mean(deg < TURN):.0%}, of those that need over 10 deg {np.mean(deg[turned] < TURN):.0%} | median {np.median(mm):.1f} mm {np.median(deg):.1f} deg | on its own piles {np.mean(taught):.0%} | {time.time() - began:.0f} s', flush=True)
        if APART is not None and len(APART) == len(right) and APART.any():
            print(f'           never taught to the model: right {right[APART].mean():.0%}, turn right {np.mean(deg[APART] < TURN):.0%}, of those that need over 10 deg {np.mean(deg[APART & turned] < TURN):.0%} ({int(APART.sum())} states)', flush=True)
        (OUT / 'read').mkdir(parents=True, exist_ok=True)
        np.savez(OUT / 'read' / f'{key.replace(" ", "")}-{share:.2f}.npz', mm=mm, deg=deg, pile=piles, need=need)  # For comparing two places state by state.


if __name__ == '__main__':
    features(sys.argv[2], sys.argv[3:]) if sys.argv[1] == 'features' else fit(sys.argv[2], *map(int, sys.argv[3:]))
