"""THE WHOLE PLAN CREDITED, against GRPO, on the saved tries of grpo-1 (262ce8a1, Jan 1 21:5xZ). After DiffusionNFT (arXiv 2509.16117): plans the model drew are noised anew, and the velocity is pulled toward plans of tries that worked and away from those that failed.
With d = v - v_old at the same noised plan, target u = noise - plan, r the share of the positive branch, the paper's loss r |v_old + b d - u|^2 + (1 - r) |v_old - b d - u|^2 is, but for a constant,
      b^2 |d|^2 + 2 b a (v_old - u) . d        a = 2 r - 1, here (success - share) / max(share, 1 - share) within the start's eight tries: in [-1, 1], 0 on average.
So it needs no stored probabilities and no clip, and it cannot run away: at most v = v_old - a (v_old - u) / b. Only the steps that were carried out count, and the six joints. b = 1.
TRAIN on cycle 4, mixed starts, from weights-3, which played it: one pass. COMPARE with weights-4: what GRPO (12 steps) made of the same tries. TEST on cycle 5: other starts, never learned from by either.
Measured, fixed beforehand: fall of the flow loss of winners minus that of losers, a start at a time (above 0: winners became likelier), 95% range over starts; and how far plans move (mm at 0.5 / 1.7 s, same first noise). Same noises for all weights.
usage: nft_try.py train LR [STEPS] | ask NAME (w3, w4 or nft-LR) | show NAME ...      DEVICE=cpu (usual) or mps, SMALL=1 a trial"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from grpo_why import KEPT, P, ROOT
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy

W, DEVICE, SMALL, SIZE, K, B = Path(__file__).parent, os.environ.get('DEVICE', 'cpu'), os.environ.get('SMALL') == '1', 8, 4, 1.


def load(name='grpo-1/weights-3'):
    if DEVICE == 'mps':
        torch.mps.set_per_process_memory_fraction(float(os.environ.get('GB', 20)) * 1e9 / torch.mps.recommended_max_memory())
    loaded = load_entity_checkpoint(ROOT / 'outputs' / name, DEVICE)
    loaded[0].float().eval()
    loaded[0].model.box_to_base = .78
    return loaded


def jobs(cycle, each=6):
    """(start, try, decision) of the mixed starts, the same for every weights, and what each try is worth."""
    z, rng = torch.load(KEPT / f'played-{cycle}.pt', map_location='cpu', weights_only=False, mmap=True), np.random.default_rng(70 + cycle)
    rows = []
    for g, kind in enumerate(z['kinds']):
        if kind != 'mixed':
            continue
        won = np.array([bool(e.success) for e in z['groups'][g]], float)
        worth = (won - won.mean()) / max(won.mean(), 1 - won.mean())
        for e, episode in enumerate(z['groups'][g]):
            own = [(g, e, int(i)) for i in rng.choice(len(episode.decisions), min(each, len(episode.decisions)), replace=False)]
            rows += [(job, float(worth[e]), each / len(own)) for job in own]
    return z, [rows[i] for i in rng.permutation(len(rows))]


def noised(z, own):
    """K noised copies of each plan: times spread evenly over (0, 1), noise by the decision's own seed. [K, rows, 50, 32]"""
    d = [z['groups'][g][e].decisions[i] for (g, e, i), _, _ in own]
    plan = torch.stack([x['latents'][-1] for x in d]).clone()
    plan[..., 6:] = 0
    draws = [torch.Generator().manual_seed(int(x['seed']) % 2 ** 31) for x in d]
    eps = torch.stack([torch.randn((K, 50, 32), generator=g) for g in draws], 1)
    t = torch.stack([(torch.arange(K) + torch.rand(K, generator=g)) / K for g in draws], 1).clamp(.01, .99)
    x = t[..., None, None] * eps + (1 - t[..., None, None]) * plan
    mask = (torch.arange(50)[None] < torch.tensor([x['rows'] for x in d])[:, None]).float()
    return d, x.to(DEVICE), t.to(DEVICE), (eps - plan)[..., :6].to(DEVICE), (mask / mask.sum(1, keepdim=True) / 6).to(DEVICE)


def velocities(model, policy, d, x, t):
    with torch.no_grad():
        v = model.model._rl_velocity_function(policy.observation([e['sample'] for e in d]))
        return torch.stack([v(x[k], t[k])[..., :6] for k in range(K)])


def batches(rows):
    for low in range(0, len(rows), SIZE):
        own = rows[low:low + SIZE]
        yield own + [(own[-1][0], 0., 0.)] * (SIZE - len(own)), len(own)
        if SMALL and low >= SIZE:
            return


def train(rate, steps=12):
    from rl_sft import open_encoder
    loaded = load()
    model, policy = loaded[0], BatchPolicy(loaded, DEVICE, sizes=(SIZE,))
    for p in model.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in model.named_parameters() if p.requires_grad}
    learns.update(open_encoder(model, 12))
    learns = {k: p for k, p in learns.items() if 'mask_head' not in k}
    model.model.rl_train_full_model = True
    z, rows = jobs(4)
    own, began, old = list(batches(rows)), time.time(), []
    for some, _ in own:
        d, x, t, _, _ = noised(z, some)
        old.append(velocities(model, policy, d, x, t).cpu())
    print(f'{len(rows)} decisions, {len(own)} batches; velocities before: {time.time() - began:.0f} s', flush=True)
    optimizer, began = torch.optim.AdamW(learns.values(), lr=rate, weight_decay=1e-10), time.time()
    steps = min(steps, len(own))
    for s, part in enumerate(np.array_split(np.arange(len(own)), steps)):
        total = 0.
        for n in part:
            some, _ = own[n]
            d, x, t, u, mask = noised(z, some)
            velocity = model.model._rl_velocity_function(policy.observation([e['sample'] for e in d]))
            worth, count = (torch.tensor([r[i] for r in some], device=DEVICE) for i in (1, 2))
            for k in range(K):
                before = old[n][k].to(DEVICE)
                away = velocity(x[k], t[k])[..., :6] - before
                loss = ((B * B * away.square() + 2 * B * worth[:, None, None] * (before - u[k]) * away).sum(-1) * mask).sum(1)
                loss = (loss * count).sum() / (K * SIZE * len(part))
                loss.backward()
                total += float(loss.detach())
            velocity.backward_prefix()
        size = float(torch.nn.utils.clip_grad_norm_(learns.values(), 1.))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f'step {s + 1} of {steps}: loss {total:.5f} gradient {size:.3f}, {time.time() - began:.0f} s', flush=True)
    torch.save({k: p.detach().cpu() for k, p in learns.items()}, KEPT / f"nft-{rate:g}{'-small' if SMALL else ''}.pt")


def ask(name):
    import byheart as b
    from so101.trajectory_data import decode_actions, decode_joints, load_trajectory
    loaded = load('grpo-1/weights-4' if name == 'w4' else 'grpo-1/weights-3')
    if name.startswith('nft-'):
        own = dict(loaded[0].named_parameters())
        with torch.no_grad():
            for k, v in torch.load(KEPT / f'{name}.pt', map_location='cpu', weights_only=True).items():
                own[k].copy_(v)
    model, policy, s, out = loaded[0], BatchPolicy(loaded, DEVICE, sizes=(SIZE,)), loaded[2], dict(loss=[], plans=[])
    for cycle in (4, 5):
        z, rows = jobs(cycle)
        for some, real in batches(rows):
            d, x, t, u, mask = noised(z, some)
            loss = ((velocities(model, policy, d, x, t) - u).square().sum(-1) * mask).sum(-1).cpu().numpy()  # [K, rows]
            out['loss'] += [dict(cycle=cycle, start=some[i][0][0], attempt=some[i][0][1], decision=some[i][0][2], success=bool(z['groups'][some[i][0][0]][some[i][0][1]].success), loss=loss[:, i].tolist()) for i in range(real)]
        states = [(g, int(i)) for g in range(len(z['groups'])) for i in np.linspace(0, len(z['groups'][g][0].decisions) - 1, 4)[[0, 2]].astype(int)]
        for low in range(0, SIZE if SMALL else len(states), SIZE):
            some = states[low:low + SIZE]
            d = [z['groups'][g][0].decisions[i] for g, i in some]
            for seed in (0, 1):
                chunks = policy.decide([e['sample'] for e in d], [seed] * len(d), 0.)[0]
                for (g, i), e, chunk in zip(some, d, chunks):
                    last = (np.asarray(e['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                    plan = decode_joints(decode_actions(np.asarray(chunk, np.float32), last, s), np.asarray(load_trajectory(P / 'rl-starts-1/data/trajectories' / z['rows'][z['chosen'][g]]['trajectory']).joint_limits))
                    out['plans'].append(dict(key=[cycle, g, i, seed], closes=int(b.closes(plan)), hand=[(1e3 * np.asarray(b.p.hand(plan[r]), float)).tolist() for r in (14, 49)]))
    (W / f"nft-ask-{name}{'-small' if SMALL else ''}.json").write_text(json.dumps(out))
    print('ASKED', name, len(out['loss']), 'decisions', len(out['plans']), 'plans', flush=True)


def show(names):
    data, rng = {n: json.loads((W / f"nft-ask-{n}{'-small' if SMALL else ''}.json").read_text()) for n in ['w3', *names]}, np.random.default_rng(0)
    for n in names:
        for cycle in (4, 5):
            of = {}
            for a, c in zip(data['w3']['loss'], data[n]['loss']):
                assert [a[k] for k in ('cycle', 'start', 'attempt', 'decision')] == [c[k] for k in ('cycle', 'start', 'attempt', 'decision')]
                if a['cycle'] == cycle:
                    of.setdefault(a['start'], {True: [], False: []})[a['success']].append(np.mean(a['loss']) - np.mean(c['loss']))
            gap = np.array([np.mean(o[True]) - np.mean(o[False]) for o in of.values() if o[True] and o[False]])
            spread = np.percentile([rng.choice(gap, len(gap)).mean() for _ in range(4000)], (2.5, 97.5))
            print(f"{n}, cycle {cycle} ({'learned from' if cycle == 4 else 'never seen'}): flow loss of winners fell more than of losers by {gap.mean() * 1e4:+.2f}e-4 ({spread[0] * 1e4:+.2f} to {spread[1] * 1e4:+.2f}), in {(gap > 0).sum()} of {len(gap)} starts; change a decision {np.mean([abs(v) for o in of.values() for w in o.values() for v in w]) * 1e4:.2f}e-4, usual loss {np.mean([np.mean(a['loss']) for a in data['w3']['loss']]):.4f}")
        far = np.array([[np.linalg.norm(np.subtract(a['hand'][i], c['hand'][i])) for i in (0, 1)] for a, c in zip(data['w3']['plans'], data[n]['plans'])])
        print(f'{n}: plans moved {far[:, 0].mean():.2f} mm at 0.5 s, {far[:, 1].mean():.2f} mm at 1.7 s')


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    train(float(rest[0]), *map(int, rest[1:])) if what == 'train' else ask(rest[0]) if what == 'ask' else show(rest)
