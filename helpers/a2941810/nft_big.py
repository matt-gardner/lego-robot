"""THE LARGER TEST: whole-plan credit (DiffusionNFT form, nft_try.py) against GRPO (262ce8a1 yes, Jan 1 22:40Z). On grpo-2's tries of updates 12-21, kept whole in outputs/grpo-2-keep.
FIXED BEFOREHAND (Jan 1 23:1xZ, two of ten batches there, none looked at):
  held back  18 mixed starts by lot (seed 7) over all updates; no start that is a repeat of a trained one, nor the other way round
  trained    both from grpo-2/weights-10 (raw), one pass over each update's remaining mixed starts in their order, 4 steps an update, 6 decisions a try, the same ones; before each update the weights of that moment count as the old ones.
             new method: rate 4e-6, b = 1. GRPO: rate 1e-6, clip .2, noise .3, as grpo-2 runs.
  measured   on the held-back starts, in BOTH measures: fall of the flow loss, and rise of the log-probability, winners minus losers, a start at a time; 95% range over starts. Above 0 and the range too = carries over. And mm the plans move.
  'better'   the new method carries over in both measures, GRPO not; or its range in a measure lies wholly above GRPO's.
CARRY  grpo-2 itself: log-probability under the weights that played update N (stored) minus that under weights-10, winners minus losers, all mixed starts of 12-21: nothing of these tries was learned from yet.
CPU, nice 19. usage: nft_big.py train nft|grpo | ask start|nft|grpo | carry | show      SMALL=1 a trial"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import nft_try as n
from grpo_why import ROOT
from rl_grpo2_lists import bare
from so101.control_model.rl_update import Path as Drawn, current_log_probs, policy_backward
from so101.rollout_policy import BatchPolicy

W, KEEP, START, NOISE, SMALL, UPDATES = Path(__file__).parent, ROOT / 'outputs/grpo-2-keep', 'grpo-2/weights-10', .3, n.SMALL, range(12, 22)
SIZE, K, B, DEVICE = n.SIZE, n.K, n.B, n.DEVICE


def tries():
    """Per update its file and mixed starts; and which starts are held back."""
    z, mixed = {}, []
    for u in UPDATES:
        if (KEEP / f'played-{u}.pt').exists():
            z[u] = torch.load(KEEP / f'played-{u}.pt', map_location='cpu', weights_only=False, mmap=True)
            mixed += [(u, g) for g, kind in enumerate(z[u]['kinds']) if kind == 'mixed']
    assert SMALL or len(z) == len(UPDATES), ('the lot is drawn over all ten updates', sorted(z))
    names = {(u, g): bare(z[u]['chosen'][g]) for u, g in mixed}
    once = [m for m in mixed if list(names.values()).count(names[m]) == 1]
    held = {once[i] for i in np.random.default_rng(7).permutation(len(once))[:3 if SMALL else 18]}
    return z, mixed, held


def rows_of(z, starts, each=6):
    """((update, start, try, decision), success, worth for the new method, worth for GRPO)"""
    out = []
    for u, g in starts:
        rng, group = np.random.default_rng([u, g]), z[u]['groups'][g]
        won = np.array([bool(e.success) for e in group], float)
        for e, episode in enumerate(group):
            for i in rng.choice(len(episode.decisions), min(each, len(episode.decisions)), replace=False):
                out.append(((u, g, e, int(i)), bool(won[e]), (won[e] - won.mean()) / max(won.mean(), 1 - won.mean()), (won[e] - won.mean()) / won.std()))
    return [out[i] for i in np.random.default_rng(len(out)).permutation(len(out))]


def batches(rows):
    for low in range(0, len(rows), SIZE):
        own = rows[low:low + SIZE]
        yield own + [(own[-1][0], own[-1][1], 0., 0.)] * (SIZE - len(own)), len(own)
        if SMALL and low >= SIZE:
            return


def noised(z, own):
    u_of = [z[u] for (u, *_), *_ in own]
    d = [f['groups'][g][e].decisions[i] for f, ((_, g, e, i), *_) in zip(u_of, own)]
    return n.noised({'groups': [[type('E', (), dict(decisions=[x]))()] for x in d]}, [((k, 0, 0), 0, 0) for k in range(len(d))])


def path_of(d):
    return Drawn(torch.stack([x['latents'] for x in d], 1).to(DEVICE), NOISE), torch.tensor([x['rows'] for x in d], device=DEVICE)


def probs(model, policy, d):
    with torch.no_grad():
        return current_log_probs(model.model._rl_velocity_function(policy.observation([x['sample'] for x in d])), *path_of(d)).cpu()


def train(how):
    from rl_sft import open_encoder
    loaded = n.load(START)
    model, policy = loaded[0], BatchPolicy(loaded, DEVICE, sizes=(SIZE,))
    for p in model.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in model.named_parameters() if p.requires_grad}
    learns.update(open_encoder(model, 12))
    learns = {k: p for k, p in learns.items() if 'mask_head' not in k}
    model.model.rl_train_full_model = True
    z, mixed, held = tries()
    never = {bare(z[u]['chosen'][g]) for u, g in held}
    optimizer, began = torch.optim.AdamW(learns.values(), lr=dict(nft=4e-6, grpo=1e-6)[how], weight_decay=1e-10), time.time()
    for update in z:
        starts = [(u, g) for u, g in mixed if u == update and (u, g) not in held]
        assert not {bare(z[u]['chosen'][g]) for u, g in starts} & never
        if not starts:
            continue
        own, old = list(batches(rows_of(z, starts))), []
        for some, _ in own:
            d, x, t, _, _ = noised(z, some)
            old.append(n.velocities(model, policy, d, x, t).cpu() if how == 'nft' else probs(model, policy, d))
        for part in np.array_split(np.arange(len(own)), min(4, len(own))):
            for k in part:
                some, _ = own[k]
                d, x, t, u, mask = noised(z, some)
                velocity = model.model._rl_velocity_function(policy.observation([e['sample'] for e in d]))
                if how == 'nft':
                    worth = torch.tensor([r[2] for r in some], dtype=torch.float32, device=DEVICE)
                    for j in range(K):
                        before = old[k][j].to(DEVICE)
                        away = velocity(x[j], t[j])[..., :6] - before
                        (((B * B * away.square() + 2 * B * worth[:, None, None] * (before - u[j]) * away).sum(-1) * mask).sum() / (K * SIZE * len(part))).backward()
                    velocity.backward_prefix()
                else:
                    policy_backward(velocity, *path_of(d), old[k].to(DEVICE), torch.tensor([r[3] for r in some], dtype=torch.float32, device=DEVICE), .2, 1 / (SIZE * len(part)))
            torch.nn.utils.clip_grad_norm_(learns.values(), 1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        print(f'{how}: update {update}, {len(starts)} starts, {len(own)} batches, {time.time() - began:.0f} s', flush=True)
    torch.save({k: p.detach().cpu() for k, p in learns.items()}, KEEP / f"{how}{'-small' if SMALL else ''}.pt")


def ask(name):
    """On the held-back starts: flow loss, log-probability, plans."""
    import byheart as b
    from so101.trajectory_data import decode_actions, decode_joints
    from grpo_why import P
    from so101.trajectory_data import load_trajectory
    loaded = n.load(START)
    if name != 'start':
        own = dict(loaded[0].named_parameters())
        with torch.no_grad():
            for k, v in torch.load(KEEP / f"{name}{'-small' if SMALL else ''}.pt", map_location='cpu', weights_only=True).items():
                own[k].copy_(v)
    model, policy, s, (z, _, held), out = loaded[0], BatchPolicy(loaded, DEVICE, sizes=(SIZE,)), loaded[2], tries(), dict(rows=[], plans=[])
    for some, real in batches(rows_of(z, sorted(held))):
        d, x, t, u, mask = noised(z, some)
        loss = ((n.velocities(model, policy, d, x, t) - u).square().sum(-1) * mask).sum(-1).mean(0).cpu().numpy()
        now = probs(model, policy, d).sum(0).numpy()
        out['rows'] += [dict(key=list(some[i][0]), success=some[i][1], loss=float(loss[i]), prob=float(now[i])) for i in range(real)]
    states = [(u, g, int(i)) for u, g in sorted(held) for i in np.linspace(0, len(z[u]['groups'][g][0].decisions) - 1, 5)[:4].astype(int)]
    for low in range(0, SIZE if SMALL else len(states), SIZE):
        some = states[low:low + SIZE]
        d = [z[u]['groups'][g][0].decisions[i] for u, g, i in some]
        for (u, g, i), e, chunk in zip(some, d, policy.decide([e['sample'] for e in d], [0] * len(d), 0.)[0]):
            last = (np.asarray(e['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
            plan = decode_joints(decode_actions(np.asarray(chunk, np.float32), last, s), np.asarray(load_trajectory(P / 'rl-starts-1/data/trajectories' / z[u]['rows'][z[u]['chosen'][g]]['trajectory']).joint_limits))
            out['plans'].append([(1e3 * np.asarray(b.p.hand(plan[r]), float)).tolist() for r in (14, 49)])
    (W / f"nft-big-{name}{'-small' if SMALL else ''}.json").write_text(json.dumps(out))
    print('ASKED', name, len(out['rows']), 'decisions of', len(held), 'starts never seen', flush=True)


def carry():
    loaded = n.load(START)
    model, policy, (z, mixed, _), out = loaded[0], BatchPolicy(loaded, DEVICE, sizes=(SIZE,)), tries(), []
    for some, real in batches(rows_of(z, mixed)):
        d = noised(z, some)[0]
        stored, before = (v.sum(0).numpy() for v in (torch.stack([x['probs'][:, :x['rows']].sum(1) for x in d], 1), probs(model, policy, d)))
        out += [dict(key=list(some[i][0]), success=some[i][1], rise=float(stored[i] - before[i])) for i in range(real)]
    (W / f"nft-big-carry{'-small' if SMALL else ''}.json").write_text(json.dumps(out))
    report('grpo-2 itself, weights that played against weights-10, log-probability', out, lambda r: r['rise'])


def report(title, rows, value, rng=np.random.default_rng(0)):
    of = {}
    for r in rows:
        if np.isfinite(value(r)):
            of.setdefault(tuple(r['key'][:2]), {True: [], False: []})[r['success']].append(value(r))
    gap = {k: np.mean(o[True]) - np.mean(o[False]) for k, o in of.items() if o[True] and o[False]}
    v = np.array(list(gap.values()))
    spread = np.percentile([rng.choice(v, len(v)).mean() for _ in range(4000)], (2.5, 97.5))
    print(f'{title}: winners minus losers {v.mean():+.4f} ({spread[0]:+.4f} to {spread[1]:+.4f}), above 0 in {(v > 0).sum()} of {len(v)} starts, median {np.median(v):+.4f}', flush=True)
    return gap


def show():
    data = {k: json.loads((W / f"nft-big-{k}{'-small' if SMALL else ''}.json").read_text()) for k in ('start', 'nft', 'grpo')}
    for how in ('nft', 'grpo'):
        rows = [dict(a, fell=a['loss'] - c['loss'], rose=c['prob'] - a['prob']) for a, c in zip(data['start']['rows'], data[how]['rows']) if a['key'] == c['key']]
        assert len(rows) == len(data['start']['rows'])
        report(f'{how}, never seen, flow loss fell', rows, lambda r: r['fell'])
        report(f'{how}, never seen, log-probability rose', rows, lambda r: r['rose'])
        far = np.array([[np.linalg.norm(np.subtract(a[i], c[i])) for i in (0, 1)] for a, c in zip(data['start']['plans'], data[how]['plans'])])
        print(f'{how}: plans moved {far[:, 0].mean():.2f} mm at 0.5 s, {far[:, 1].mean():.2f} mm at 1.7 s')


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    dict(train=train, ask=ask, carry=carry, show=show)[what](*rest)
