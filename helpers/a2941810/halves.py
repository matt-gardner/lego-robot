"""HOW MUCH OF AN UPDATE'S DIRECTION IS SIGNAL? (262ce8a1, Jan 2 03:1xZ) Within one update, all at the same weights: halves of the starts by lot, the cosine of their two gradients; by kind of start and by part of the model;
and the same with each start's tries given each other's outcomes by lot, which must give 0. Goes into the decision page for Matt.
FIXED BEFOREHAND, before any result was seen: every try's gradient is taken by itself (log-probability of what it did, 8 decisions by lot, in place of the trainer's 10), at a million and a half numbers of the weights drawn by lot, each part of
the model with its own share. An update's gradient is their sum times what each try is worth, so halves, kinds and shuffled outcomes need no further pass. Starts where nothing is worth anything (all failed) count as starts all the same.
  cosine c of halves of n/2 starts -> the cosine of two whole updates of n starts is 2c/(1+c); with r = c / (n/2 (1-c)) a start, m starts reach C at m = C / (r (1-C)). Here C = .3.
  range: of the shuffled outcomes, 2.5-97.5%. Main figure: all starts, all parts, in the optimizer's units ('step'); the plain gradient beside it.
usage: halves.py take NAME STATE.pt|WEIGHTS-FOLDER PLAYED.pt ...    CPU, nice 19; into outputs/grpo-2/split-half/NAME.pt
       halves.py show NAME ..."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT, NOISE, EACH, NUMBERS = Path(os.environ['LEGO_ROOT']) / 'outputs/grpo-2/split-half', .3, 8, 1_500_000
PARTS = dict(encoder='.vision_model.', connector='.connector.', expert='.lm_expert.')
part_of = lambda key: next((name for name, sign in PARTS.items() if sign in key), 'rest')


def take(name, weights, *files):
    import nft_try as n
    from so101.control_model.image_parts import image_parts
    from so101.control_model.rl_update import Path as Drawn, policy_backward
    from so101.grpo import worth
    from so101.grpo_starts import group_of
    from so101.rollout_policy import BatchPolicy

    loaded = n.load('grpo-2/weights-10')
    model = loaded[0].model
    for p in model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in loaded[0].named_parameters() if p.requires_grad}
    for key, p in image_parts(model, 12).items():
        p.requires_grad_(True)
        learns[key] = p
    learns = {k: p for k, p in learns.items() if 'mask_head' not in k}
    model.rl_train_full_model = True
    state = torch.load(weights, map_location='cpu', weights_only=False, mmap=True)
    missing = [k for k in learns if k not in state['learned']]
    assert not missing, missing[:3]
    with torch.no_grad():
        for key, p in learns.items():
            p.copy_(state['learned'][key])
    order, moments = [k for k in state['learned']], state['learner']['optimizer']['state']
    square = {k: moments[i]['exp_avg_sq'] for i, k in enumerate(order) if i in moments}
    learns = {k: p for k, p in learns.items() if k in square}
    rng, count = np.random.default_rng(3), {part: sum(p.numel() for k, p in learns.items() if part_of(k) == part) for part in {part_of(k) for k in learns}}
    picks = {}
    for k, p in learns.items():  # An equal number from every part at most; ``weight`` makes up for it, so that a sum over the picks stands for the sum over all.
        share = min(1., NUMBERS / len(count) / count[part_of(k)])
        picks[k] = torch.from_numpy(np.sort(rng.choice(p.numel(), max(1, round(share * p.numel())), replace=False)))
    weight = torch.cat([torch.full((len(picks[k]),), p.numel() / len(picks[k])) for k, p in learns.items()])
    part = sum(([part_of(k)] * len(picks[k]) for k in learns), [])
    scale = torch.cat([square[k].flatten()[picks[k]].float().sqrt() for k in learns])
    policy, rows, found, apart, began = BatchPolicy(loaded, 'cpu', sizes=(EACH,)), [], [], [], time.time()
    for file in files:
        z = torch.load(file, map_location='cpu', weights_only=False, mmap=True)
        values, kinds = worth(z['groups'], .5, .1)
        for g, (start, group) in list(enumerate(zip(z['chosen'], z['groups'])))[:5 if os.environ.get('SMALL') else None]:
            for e, episode in enumerate(group[:2] if os.environ.get('SMALL') else group):
                some = [episode.decisions[i] for i in sorted(np.random.default_rng([z['update'], g, e]).choice(len(episode.decisions), min(EACH, len(episode.decisions)), replace=False))]
                real = len(some)
                row = dict(update=z['update'], start=g, name=start, kind=group_of(z['rows'][start]), outcome=kinds[g], worth=float(values[g][e]), success=episode.success, decisions=len(episode.decisions))
                if kinds[g] in ('all failed', 'error'):
                    rows.append(row), found.append(torch.zeros(len(weight)))
                    continue
                some += [some[-1]] * (EACH - real)
                drawn = Drawn(torch.stack([d['latents'] for d in some], 1), NOISE)
                value = torch.tensor([1.] * real + [0.] * (EACH - real))
                now = policy_backward(model._rl_velocity_function(policy.observation([d['sample'] for d in some])), drawn, torch.tensor([d['rows'] for d in some]), None, value, .2, 1 / real)[2]
                apart.append(float((now.sum(0) - torch.stack([d['probs'][:, :d['rows']].sum() for d in some]))[:real].abs().mean()))
                found.append(torch.cat([(p.grad.flatten()[picks[k]] if p.grad is not None else torch.zeros(len(picks[k]))) for k, p in learns.items()]))
                rows.append(row)
                for p in learns.values():
                    p.grad = None
            print(f"{time.strftime('%T')} update {z['update']} start {g} {kinds[g]}, {len(rows)} tries, {time.time() - began:.0f} s, apart from the stored probability {np.mean(apart or [0]):.4f}", flush=True)
    torch.save(dict(rows=rows, gradients=torch.stack(found), weight=weight, scale=scale, part=part, state=str(weights), update=state['update'], apart=float(np.mean(apart))), OUT / f'{name}.pt')
    print('TAKEN', name, len(rows), flush=True)


def table(rows, products, rng, splits=400, shuffles=400):
    """``products``: try by try, of one part. Cosine of halves of the starts, and where shuffled outcomes put it."""
    worths, start = np.array([r['worth'] for r in rows]), np.array([f"{r['update']}-{r['start']}" for r in rows])
    names = list(dict.fromkeys(start))
    each = [np.flatnonzero(start == name) for name in names]
    if len(names) < 4:
        return None
    halves = np.array([rng.permutation(len(names)) < len(names) // 2 for _ in range(splits)], float)

    def cosine(w):
        own = np.zeros((len(names), len(rows)))
        for s, which in enumerate(each):
            own[s, which] = w[which]
        gram = own @ products @ own.T  # Start by start.
        other = 1 - halves
        dot, a, b = (np.einsum('ks,st,kt->k', x, gram, y) for x, y in ((halves, other), (halves, halves), (other, other)))
        off = gram - np.diag(np.diag(gram))
        return float(np.mean(dot / np.sqrt(np.maximum(a * b, 1e-30)))), float(off.sum() / max(np.diag(gram).sum(), 1e-30) / (len(names) - 1))
    real, lot = cosine(worths), []
    for _ in range(shuffles):
        w = worths.copy()
        for which in each:
            w[which] = w[rng.permutation(which)]
        lot.append(cosine(w))
    lot = np.array(lot)
    return dict(starts=len(names), cosine=real[0], chance=(lot[:, 0].mean(), *np.percentile(lot[:, 0], (2.5, 97.5))), a_start=real[1], a_start_chance=tuple(np.percentile(lot[:, 1], (2.5, 97.5))), beyond=float((lot[:, 0] >= real[0]).mean()))


def show(*names):
    for name in names:
        z = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False)
        rows, g, part = z['rows'], z['gradients'].double(), np.array(z['part'])
        print(f"\n{name}: {len(rows)} tries at the weights of update {z['update']}; stored probabilities apart {z['apart']:.4f}")
        for unit in ('step', 'gradient'):
            own = g * z['weight'].double().sqrt() / (z['scale'].double() + 1e-12 if unit == 'step' else 1.)
            products = {p: (own[:, torch.from_numpy(part == p)] @ own[:, torch.from_numpy(part == p)].T).numpy() for p in dict.fromkeys(part)}
            products = dict(all=sum(products.values()), **products)
            kinds = dict(all=lambda r: True, places=lambda r: r['kind'].startswith('place'), mixed=lambda r: r['outcome'] == 'mixed', push=lambda r: r['kind'] == 'push', others=lambda r: r['kind'] in ('grasp', 'view'))
            for which, fits in kinds.items():
                i = np.flatnonzero([fits(r) for r in rows])
                for p, whole in products.items():
                    if (p == 'all' or which == 'all') and len(i) and (t := table([rows[k] for k in i], whole[np.ix_(i, i)], np.random.default_rng(0))):
                        c, half = t['cosine'], t['starts'] / 2
                        full = 2 * c / (1 + c) if c > -1 else float('nan')
                        need = .3 / .7 * half * (1 - c) / c if c > 0 else float('inf')
                        print(f"  {unit:8} {which:7} {p:10} {t['starts']:3} starts: halves {c:+.4f}, chance {t['chance'][0]:+.4f} ({t['chance'][1]:+.4f} to {t['chance'][2]:+.4f}), share of chance as high {t['beyond']:.2f} | whole {full:+.4f} | starts for .3: {need:.0f} | a start {t['a_start']:+.5f} ({t['a_start_chance'][0]:+.5f} to {t['a_start_chance'][1]:+.5f})")


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    dict(take=take, show=show)[what](*rest)
