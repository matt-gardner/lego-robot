"""DOES LEARNING FROM ALL DECISIONS OF A TRY POINT THE RIGHT WAY MORE? (option B of decision-page.md) On the kept tries of one update, mixed starts only: the gradient of EVERY decision, kept in pieces of eight that follow each other in time.
FIXED BEFOREHAND (Jan 2 06:0xZ): along the true direction of each joint (steer.py), outcome made from the push over ALL decisions. Ten by lot, as the trainer does, gave about .06 (eight: .055); all of them should give about .13 (root of 47/8 = 2.4 times).
  Holds if the mean over the six joints is above .09, half way. Then the real outcome: halves of the starts and within a start, with all decisions.
CPU, nice 19. usage: all_decisions.py take NAME STATE.pt PLAYED.pt | show NAME PLAYED.pt      NAME as in halves.py (its picks and scale are used)"""
import sys
import time

import numpy as np
import torch

from halves import EACH, NOISE, NUMBERS, OUT, part_of, table
from steer import mixed_starts
from within import pushes, within, worth


def take(name, weights, file):
    import nft_try as n
    from so101.control_model.image_parts import image_parts
    from so101.control_model.rl_update import Path as Drawn, policy_backward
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
    with torch.no_grad():
        for key, p in learns.items():
            p.copy_(state['learned'][key])
    moments, order = state['learner']['optimizer']['state'], list(state['learned'])
    learns = {k: p for k, p in learns.items() if order.index(k) in moments}
    rng, count = np.random.default_rng(3), {part: sum(p.numel() for k, p in learns.items() if part_of(k) == part) for part in {part_of(k) for k in learns}}
    picks = {k: torch.from_numpy(np.sort(rng.choice(p.numel(), max(1, round(min(1., NUMBERS / len(count) / count[part_of(k)]) * p.numel())), replace=False))) for k, p in learns.items()}
    kept = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False)
    assert torch.equal(torch.cat([moments[order.index(k)]['exp_avg_sq'].flatten()[picks[k]].float().sqrt() for k in learns]), kept['scale']), 'not the same picks'
    z, policy, rows, pieces, sizes, began = torch.load(file, map_location='cpu', weights_only=False, mmap=True), BatchPolicy(loaded, 'cpu', sizes=(EACH,)), [], [], [], time.time()
    for (u, g), tries in mixed_starts(kept['rows']).items():
        for e, number in enumerate(tries):
            decisions = z['groups'][g][e].decisions
            for low in range(0, len(decisions), EACH):
                some = decisions[low:low + EACH]
                real = len(some)
                some = [*some, *[some[-1]] * (EACH - real)]
                policy_backward(model._rl_velocity_function(policy.observation([d['sample'] for d in some])), Drawn(torch.stack([d['latents'] for d in some], 1), NOISE), torch.tensor([d['rows'] for d in some]), None,
                                torch.tensor([1.] * real + [0.] * (EACH - real)), .2, 1.)
                whole = torch.cat([(p.grad.flatten()[picks[k]] if p.grad is not None else torch.zeros(len(picks[k]))) for k, p in learns.items()])
                for p in learns.values():
                    p.grad = None
                size = float(whole.abs().max()) or 1.
                pieces.append((whole / size).half()), sizes.append(size), rows.append(dict(number=int(number), update=u, start=g, **{'try': e}, low=low, real=real, of=len(decisions)))
        print(time.strftime('%T'), 'start', g, len(pieces), 'pieces', f'{time.time() - began:.0f} s', flush=True)
        torch.save(dict(rows=rows, pieces=torch.stack(pieces), sizes=sizes), OUT / f'{name}-pieces.pt')
    print('PIECES TAKEN', flush=True)


def show(name, file):
    kept, z, found = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False), torch.load(OUT / f'{name}-pieces.pt', weights_only=False), torch.load(OUT / f'{name}-steer.pt', weights_only=True)
    unit, rows, rng = (kept['weight'].double().sqrt() / (kept['scale'].double() + 1e-12)), kept['rows'], np.random.default_rng(0)
    starts = {k: v for k, v in mixed_starts(rows).items() if any(p['start'] == k[1] for p in z['rows'])}
    whole = torch.zeros(len(rows), len(unit), dtype=torch.float64)
    for row, piece, size in zip(z['rows'], z['pieces'], z['sizes']):
        whole[row['number']] += piece.double() * size * unit
    won, push = np.array([float(bool(r['success'])) for r in rows]), pushes([file], rows)['all']
    ten = kept['gradients'].double() * unit
    means = dict(eight=[], all=[])
    for joint in range(6):
        way = sum(found[g, joint].double() * unit for _, g in starts)
        way = way / way.norm()
        for how, tries in (('eight', ten), ('all', whole)):
            def along(shuffled):
                w = np.zeros(len(rows))
                for i in starts.values():
                    made = np.zeros(8)
                    made[np.argsort(-push[i, joint])[:int(won[i].sum())]] = 1.
                    w[i] = worth(rng.permutation(made) if shuffled else made)
                g = torch.from_numpy(w) @ tries
                return float(g @ way / g.norm())
            lot, real = [along(True) for _ in range(200)], along(False)
            means[how].append((real, lot))
            print(f"joint {joint}, outcome from all decisions, learning from {how:5}: along the true direction {real:+.4f}, chance {np.percentile(lot, 2.5):+.4f} to {np.percentile(lot, 97.5):+.4f}")
    for how, own in means.items():
        lot = np.mean([l for _, l in own], 0)
        print(f"MEAN of six joints, {how:5}: {np.mean([r for r, _ in own]):+.4f}, chance {np.percentile(lot, 2.5):+.4f} to {np.percentile(lot, 97.5):+.4f}")
    # The trainer shares a try's worth among its decisions, so a long try counts no more than a short one; the sum above is the exact gradient. Beside it, added before anything was seen.
    alike, own = whole / torch.tensor([max(1, r['decisions']) for r in rows], dtype=torch.float64)[:, None], []
    for joint in range(6):
        way, w = sum(found[g, joint].double() * unit for _, g in starts), np.zeros(len(rows))
        for i in starts.values():
            made = np.zeros(8)
            made[np.argsort(-push[i, joint])[:int(won[i].sum())]] = 1.
            w[i] = worth(made)
        g = torch.from_numpy(w) @ alike
        own.append(float(g @ way / g.norm() / way.norm()))
    print(f'all, each try alike as the trainer does: mean {np.mean(own):+.4f}, by joint {np.round(own, 3).tolist()}')
    products, index = (whole @ whole.T).numpy(), np.concatenate(list(starts.values()))
    t = table([dict(rows[n], worth=w) for i in starts.values() for n, w in zip(i, worth(won[i]))], products[np.ix_(index, index)], np.random.default_rng(0))
    f, l, across = within(starts, won, products, np.random.default_rng(0))
    print(f"REAL outcome, all decisions: halves of {t['starts']} starts {t['cosine']:+.4f} (chance {t['chance'][1]:+.4f} to {t['chance'][2]:+.4f}) | within a start {np.mean([v[0] for v in f.values()]):+.4f} (chance {np.percentile(l.mean(1), 2.5):+.4f} to {np.percentile(l.mean(1), 97.5):+.4f})")
    print('ALL DECISIONS DONE', flush=True)


if __name__ == '__main__':
    dict(take=take, show=show)[sys.argv[1]](*sys.argv[2:])
