"""SIDE TEST (262ce8a1, Jan 1 11:15Z; nothing of it goes into the main weights before Matt has seen it): does the model learn what its actions do, from its own plays with the actions really carried out?
Every step of the fork = the 155 taught answers as in arm D of fork_learn.py (4e-5) + 96 moments of own plays on training piles, loss ONLY on direction and depth, action loss 0, noise level .001 to .1.
(The box needs pictures of the future, which plays do not keep: it is left out. Depth is taught only where the piece lies inside the picture, direction everywhere.)
  F  real actions | S  the same, the actions shuffled among the moments of a group | D  without these moments: the measure for both
A step's 96 moments by kind: pushed 20, lost 16, empty 20, beside 14, taken 10, carried 8, far 8.  Kinds as in foresee.py; a piece that stays is
  empty   hand within 6 cm of it, the jaws shut in these rows and it is never held | beside  the same without shutting | far  the hand is farther away
MEASURED on plays of the two standard tests (piles never taught), at 0, 10 and 30 looks:
  push      foreseen share of pushes at row 50                                (foresee.py)
  in hand   says "in the hand" at row 50 though it is not: pushed | empty + beside
  follows   how far other actions move the answer / how far the piece shifts in view, where the camera goes over 3 cm and the piece stays
FIXED BEFOREHAND, F against its own look 0, ranges over plays:
  BETTER   push +.15 or more AND in hand -20 points or more, both 95% ranges clear of 0, AND follows +.15 or more
  HARM     (arm D dropped by 262ce8a1 at 11:36Z, before any result: the measure is now F's own look 0 and the control S) against S at the same look: untaught RIGHT 5 points lower, or a limit of the panel broken that D keeps, or its own plans close 5 points more often over 10 mm too high or over 10 mm beside
  CONSEQUENCES, NOT AVERAGES   F better than S in push and follows
usage: foretell.py prepare | score WEIGHTS TITLE (weights below outputs) | show NAME=FOLDER ..."""
from collections import Counter
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b
import foresee as f

W, ROWS, HAND = Path(__file__).parent, 50, np.array([0., .018, .071])
SHARES = dict(pushed=20, lost=16, empty=20, beside=14, taken=10, carried=8, far=8)
FILES = dict(train=W / 'foretell-train.pkl', held=W / 'foretell-held.pkl')


def prepare():
    import loop_publish
    import mitsuba as mi
    from so101.control_model.seen_command import middle_of
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import encode_actions, encode_joints, load_trajectory
    from so101.wrist_renderer import PartLibrary
    mi.set_variant('metal_ad_rgb')
    never, rig, library = loop_publish.barred() | set(json.loads((W / 'held-sets.json').read_text())['piles']), wrist_rig(), PartLibrary()
    norm = json.loads((b.ROOT / 'outputs/loop-1-fork-390/weights-880-mean/metadata.json').read_text())['normalization']
    data = b.P / 'other-commands/rl-starts-1/data/trajectories'
    for part, bases, most in (('train', [b.P / 'loop/plays'], 900), ('held', [b.P / f'other-commands/standard-{n}/attempts' for n in ('loop390', 'loop921')], 250)):
        found, left = [], Counter()
        for base in bases:
            for line in map(json.loads, (base / 'attempts.jsonl').read_text().splitlines()):
                pile = line['trajectory'].split('/')[0]
                if line['command'] not in ('grasp', 'place') or part == 'train' and (pile in never or loop_publish.ask_only(pile)):
                    left[line['command'] if line['command'] not in ('grasp', 'place') else 'pile not for lessons'] += 1
                    continue
                folder = next((x for x in (data / line['trajectory'], b.P / 'loop/answered/trajectories' / line['trajectory']) if (x / 'trajectory.json').exists()), None)
                if folder is None:
                    left['no folder'] += 1
                    continue
                m, d, t0 = f.Once(base / f"motion/{line['attempt']}.npz"), f.Once(base / f"decisions/{line['attempt']}.npz"), load_trajectory(folder)
                hull = library.hull(t0.parts[line['target']])
                limits, middle = np.asarray(t0.joint_limits), (hull.min(0) + hull.max(0)) / 2
                t, body, links, jaw = m['time_s'], m['body_poses_xyz_wxyz'][:, line['target']], m['arm_poses_xyz_wxyz'][:, rig['link']], m['joint_positions_rad'][:, 5]
                piece, (origin, axes), applied = body[:, :3], f.frames_of(links, rig), m['applied_joint_targets_rad']
                inside, held = np.einsum('nij,ni->nj', axes, piece - origin), f.held_of(piece, origin, axes)
                middles = np.array([middle_of(x, middle) for x in body])
                rays = np.einsum('nij,ni->nj', axes, middles - origin)
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                for k, at in enumerate(d['time_s']):
                    g = int(np.argmin(abs(t - at)))
                    if g + ROWS >= len(t) or abs(t[g + ROWS] - t[g] - ROWS / f.HZ) > .05:
                        continue
                    kind, way = f.kind_of(piece, held, g, inside)
                    if kind is None:
                        continue
                    if kind == 'stays':
                        shut = jaw[g:g + ROWS + 1]
                        kind = 'far' if np.linalg.norm(inside[g] - HAND) > .06 else 'empty' if shut.max() > .15 and shut[-10:].min() < .1 and shut[0] > shut.min() + .1 else 'beside'
                    sample = {key: np.array(d[key][k]) for key in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
                    last = (sample['history_action'][-1] * np.asarray(norm['action_std']) + np.asarray(norm['action_mean'])).astype(np.float32)
                    ticks = np.clip(np.round(t[g + 1:g + ROWS + 1] / .002).astype(int) - 1, 0, len(applied) - 1)
                    first, s = d['roles'][k].tolist().index('object'), slice(g + 1, g + ROWS + 1)
                    z = np.maximum(inside[s, 2], 1e-3)
                    shown = (inside[s, 2] > .01) & (abs(inside[s, 0] / z) < .78) & (abs(inside[s, 1] / z) < .585)  # Inside the picture: 61 degrees high, 4:3.
                    box, depth, known, sure = np.zeros((ROWS, 4, 8), np.float32), np.zeros((ROWS, 4), np.float32), np.zeros((ROWS, 4), np.float32), np.zeros((ROWS, 4), np.float32)
                    box[:, first, :3], depth[:, first], known[:, first], sure[:, first] = rays[s], np.where(shown, inside[s, 2], 0), shown, 1
                    sample.update(task=line['command'], roles=d['roles'][k].tolist(), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, np.float32), entity_camera_position=np.zeros((4, 3), np.float32),
                                  actions=encode_actions(encode_joints(applied[ticks], limits).astype(np.float32), last, norm).astype(np.float32), action_is_pad=np.zeros(ROWS, bool), future_box=box, future_box_known=np.zeros((ROWS, 4), np.float32),
                                  future_visibility=known, future_depth_m=depth, future_depth_valid=known, future_center_valid=sure, future_shape_valid=sure)
                    found.append(dict(base=str(base), decision=k, attempt=line['attempt'], success=bool(line['success']), command=line['command'], group=kind, way=way, first=first, sample=sample, limits=limits, last=last,
                                      planned=encode_actions(encode_joints(d['plan_rad'][k], limits).astype(np.float32), last, norm).astype(np.float32),
                                      piece=piece[g:g + ROWS + 1].copy(), origin=origin[g:g + ROWS + 1].copy(), axes=axes[g:g + ROWS + 1].copy()))
        rng, chosen = np.random.default_rng(0), []
        for g in SHARES:
            own = [r for r in found if r['group'] == g]
            chosen += [own[i] for i in sorted(rng.permutation(len(own))[:most])]
        for where in sorted({(r['base'], r['attempt']) for r in chosen}):
            images = np.load(Path(where[0]) / f'decisions/{where[1]}.npz')['images']
            for r in chosen:
                if (r['base'], r['attempt']) == where:
                    r['sample']['images'] = images[r['decision']].copy()
        FILES[part].write_bytes(pickle.dumps(chosen))
        print('READY', part, 'all', dict(Counter(r['group'] for r in found)), 'kept', dict(Counter(r['group'] for r in chosen)), 'plays', len({r['attempt'] for r in chosen}), 'left out', dict(left), flush=True)


class Extra:
    """The moments of a step, and their loss."""

    def __init__(self, shuffled):
        self.rows, self.shuffled, self.rng, self.queues = pickle.loads(FILES['train'].read_bytes()), shuffled, np.random.default_rng(5), {}
        self.of = {g: [i for i, r in enumerate(self.rows) if r['group'] == g] for g in SHARES}

    def next(self, g, n):
        q = self.queues.setdefault(g, [])
        while len(q) < n:
            q += [self.of[g][i] for i in self.rng.permutation(len(self.of[g]))]
        self.queues[g] = q[n:]
        return q[:n]

    def loss(self, trainer, policy, config):
        import torch
        from torch.utils.data import default_collate
        samples = []
        for g, n in SHARES.items():
            own = [dict(self.rows[i]['sample']) for i in self.next(g, n)]
            if self.shuffled:
                acts = [x['actions'] for x in own]
                own = [dict(x, actions=acts[i - 1]) for i, x in enumerate(own)]
            samples += own
        batch = default_collate(samples)
        batch['images'] = batch['images'].float().div_(255)
        model, usual = policy.model, policy.model.sample_time
        model.sample_time = lambda n, device: .001 + .099 * torch.rand(n, device=device)
        try:
            return trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 0., 1., 1., micro_batch_size=4, accumulate_gradients=True, loss_scale=1., depth=(.02, .8))[0]  # Outside the picture the direction counts fully: that is where a pushed piece may go.
        finally:
            model.sample_time = usual


def measure(policies, file):
    """Answers to the held moments: for the deed, for another moment's actions; and two plans of its own where the hand is near."""
    import torch
    from so101.rollout_policy import NEEDED
    from so101.trajectory_data import decode_actions, decode_joints
    from torch.nn.functional import pad
    policy, config, norm = policies.policy, policies.policy.config, policies.normalization
    rows, model, out, other = pickle.loads(FILES['held'].read_bytes()), policy.model, [], {}
    shape, rng = (config.chunk_size, config.max_action_dim), np.random.default_rng(1)
    for g in SHARES:
        turned = rng.permutation([i for i, r in enumerate(rows) if r['group'] == g])
        other.update(zip(turned.tolist(), np.roll(turned, 1).tolist()))
    for low in range(0, len(rows), 8):
        own = rows[low:low + 8]
        with torch.no_grad():
            needed = [{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own]
            seen, answers = policies.observation(needed), {}
            for name, actions in (('deed', [r['sample']['actions'] for r in own]), ('another', [rows[other[low + i]]['sample']['actions'] for i in range(len(own))])):
                a = torch.from_numpy(np.stack(actions)).float().to('mps')
                noise = torch.randn((1, *shape), generator=torch.Generator().manual_seed(0)).expand(len(own), *shape).to('mps')
                _, box, depth, *_ = model.forward_entity(*seen[:5], pad(a, (0, shape[1] - a.shape[-1])), *seen[5:], noise=noise, time=torch.full((len(own),), .02, device='mps'))
                answers[name] = box[..., :3].float().cpu().numpy(), depth.float().exp().cpu().numpy()
            plans = [policies.decide(needed, [n] * len(own))[0] for n in range(2)]
        for i, r in enumerate(own):
            off = []
            for chunk in plans:
                plan = decode_joints(decode_actions(np.asarray(chunk[i], np.float32), r['last'], norm), r['limits'])
                k = int(b.closes(plan))
                way = 1e3 * (np.asarray(b.p.hand(plan[min(k, 49)]), float) - r['piece'][0])
                off.append([k, float(way[2]), float(np.hypot(*way[:2]))])
            out.append({name: (box[i, :, r['first']], depth[i, :, r['first']]) for name, (box, depth) in answers.items()} | dict(plans=off))
    Path(file).write_bytes(pickle.dumps(out))


def numbers(rows, ans):
    """Per moment what the three measures need."""
    at = lambda a, k: a[0][k] / max(a[0][k][2], .2) * a[1][k]
    found = []
    for r, a in zip(rows, ans, strict=True):
        true, said, good = f.moves(r, a['deed'])
        inside = lambda k: r['axes'][k].T @ (r['piece'][k] - r['origin'][k])
        shift = np.linalg.norm(inside(50) - inside(0))
        near = np.linalg.norm(inside(0) - HAND) < .06
        found.append(dict(attempt=r['attempt'], group=r['group'], dot=float(true[49] @ said[49]), size=float(true[49] @ true[49]), good=bool(good[49]),
                          near=near, away=np.linalg.norm(inside(50) - HAND) > .02, says=np.linalg.norm(at(a['deed'], 49) - HAND) < .02,
                          moves=r['group'] in ('empty', 'beside', 'far') and np.linalg.norm(r['origin'][50] - r['origin'][0]) > .03, change=float(np.linalg.norm(at(a['deed'], 49) - at(a['another'], 49))), shift=float(shift),
                          plans=[p for p in a['plans'] if p[0] < 50] if near and r['group'] in ('empty', 'beside') else []))
    return found


MEASURES = {
    'push': lambda v: sum(x['dot'] for x in v if x['group'] == 'pushed' and x['good']) / max(1e-9, sum(x['size'] for x in v if x['group'] == 'pushed' and x['good'])),
    'in hand, pushed': lambda v: float(np.mean([x['says'] for x in v if x['group'] == 'pushed' and x['near'] and x['away']] or [np.nan])),
    'in hand, stayed': lambda v: float(np.mean([x['says'] for x in v if x['group'] in ('empty', 'beside') and x['away']] or [np.nan])),
    'in hand, right when it is': lambda v: float(np.mean([x['says'] for x in v if x['group'] in ('taken', 'carried') and not x['away']] or [np.nan])),
    'follows': lambda v: float(np.median([x['change'] for x in v if x['moves']] or [np.nan]) / np.median([x['shift'] for x in v if x['moves']] or [np.nan])),
    'plans over 10 mm too high': lambda v: float(np.mean([p[1] > 10 for x in v for p in x['plans']] or [np.nan])),
    'plans over 10 mm beside': lambda v: float(np.mean([p[2] > 10 for x in v for p in x['plans']] or [np.nan])),
}


def show(*names):
    rows, rng = pickle.loads(FILES['held'].read_bytes()), np.random.default_rng(0)
    base = None
    for name in names:
        name, file = name.split('=')
        now = numbers(rows, pickle.loads(Path(file).read_bytes()))
        base = base or now
        each = {}
        for i, x in enumerate(now):
            each.setdefault(x['attempt'], []).append(i)
        each, line = list(each.values()), []
        picks = [[i for j in rng.integers(len(each), size=len(each)) for i in each[j]] for _ in range(400)]
        for title, of in MEASURES.items():
            gone = [of([now[i] for i in p]) - of([base[i] for i in p]) for p in picks]
            line.append(f'{title} {of(now):.2f} ({np.nanpercentile(gone, 2.5):+.2f} to {np.nanpercentile(gone, 97.5):+.2f})')
        print(f'{name:10}', ' | '.join(line), flush=True)


def score(weights, file):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    measure(BatchPolicy(loaded, sizes=(8,)), file)


if __name__ == '__main__':
    dict(prepare=prepare, show=show, score=score)[sys.argv[1]](*sys.argv[2:])
