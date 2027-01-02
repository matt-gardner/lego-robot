"""The TRUE direction behind the artificial outcomes of within.py, without any chance: what in the weights 'every plan a little more to the positive side of joint j' means. From one try of every mixed start, eight decisions, at the same weights and the same picks as NAME.pt.
Then: (1) do halves of the starts agree on it? This is a strong, known signal; if not, the measure or the sums are wrong. (2) how far the gradient that the played tries give for that outcome points along it, i.e. how much of such an update goes the right way. Chance: outcomes shuffled.
FIXED before it was seen; asked for by 262ce8a1 (a gradient known to carry a signal). CPU. usage: steer.py take NAME STATE.pt PLAYED.pt | show NAME PLAYED.pt"""
import sys
import time

import numpy as np
import torch

from halves import EACH, NOISE, OUT
from within import pushes, worth


def mixed_starts(rows):
    of, count = {}, {}
    for n, r in enumerate(rows):
        key = r['update'], r['start']
        r['try'] = count[key] = count.get(key, -1) + 1
        if r['outcome'] == 'mixed':
            of.setdefault(key, []).append(n)
    return {k: np.array(v) for k, v in of.items() if len(v) == 8 and all(rows[n]['success'] is not None for n in v)}


def take(name, weights, file):
    import nft_try as n
    import halves
    from so101.control_model.flow_rl import finish_velocity_backward, transition_distribution
    from so101.control_model.image_parts import image_parts
    from so101.control_model.rl_update import Path as Drawn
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
    moments = state['learner']['optimizer']['state']
    square = {k for i, k in enumerate(state['learned']) if i in moments}
    learns = {k: p for k, p in learns.items() if k in square}
    rng, count = np.random.default_rng(3), {part: sum(p.numel() for k, p in learns.items() if halves.part_of(k) == part) for part in {halves.part_of(k) for k in learns}}
    picks = {k: torch.from_numpy(np.sort(rng.choice(p.numel(), max(1, round(min(1., halves.NUMBERS / len(count) / count[halves.part_of(k)]) * p.numel())), replace=False))) for k, p in learns.items()}  # As in halves.take.
    kept = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False)
    scale = torch.cat([moments[list(state['learned']).index(k)]['exp_avg_sq'].flatten()[picks[k]].float().sqrt() for k in learns])
    assert torch.equal(scale, kept['scale']), 'not the same picks'
    z, policy, found, began = torch.load(file, map_location='cpu', weights_only=False, mmap=True), BatchPolicy(loaded, 'cpu', sizes=(EACH,)), {}, time.time()
    for u, g in mixed_starts(kept['rows']):
        episode = z['groups'][g][0]
        d = [episode.decisions[i] for i in np.random.default_rng([u, g, 0]).choice(len(episode.decisions), EACH, replace=len(episode.decisions) < EACH)]
        path, steps = Drawn(torch.stack([x['latents'] for x in d], 1), NOISE), torch.tensor([x['rows'] for x in d])
        counted = (torch.arange(path.latents.shape[2])[None] < steps[:, None]).float()
        for joint in range(6):
            velocity = model._rl_velocity_function(policy.observation([x['sample'] for x in d]))
            for latent, _, at, size, _ in path.steps():
                mean, std = transition_distribution(latent, velocity(latent, torch.full((len(latent),), at)), at, size, NOISE)
                (-(mean[..., joint] * counted).sum() / std / EACH).backward()
            finish_velocity_backward(velocity)
            found[g, joint] = torch.cat([(p.grad.flatten()[picks[k]] if p.grad is not None else torch.zeros(len(picks[k]))) for k, p in learns.items()])
            for p in learns.values():
                p.grad = None
        print(time.strftime('%T'), 'start', g, f'{time.time() - began:.0f} s', flush=True)
    torch.save(found, OUT / f'{name}-steer.pt')


def show(name, file):
    kept, found = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=False), torch.load(OUT / f'{name}-steer.pt', weights_only=True)
    rows, unit = kept['rows'], kept['weight'].double().sqrt() / (kept['scale'].double() + 1e-12)
    starts, tries = mixed_starts(rows), kept['gradients'].double() * unit
    push, won, rng, way = pushes([file], rows), np.array([float(bool(r['success'])) for r in rows]), np.random.default_rng(0), {}
    for joint in range(6):
        each = torch.stack([found[g, joint].double() * unit for _, g in starts])
        gram, c = (each @ each.T).numpy(), []
        for _ in range(400):
            a = rng.permutation(len(each)) < len(each) // 2
            a, b = a.astype(float), 1. - a
            c.append(a @ gram @ b / np.sqrt((a @ gram @ a) * (b @ gram @ b)))
        way[joint] = each.sum(0) / each.sum(0).norm()
        print(f'TRUE direction of joint {joint}: halves of the {len(each)} starts agree {np.mean(c):+.3f}')
    for which, by in push.items():
        for joint in range(6):
            def along(shuffled):
                w = np.zeros(len(rows))
                for i in starts.values():
                    made = np.zeros(8)
                    made[np.argsort(-by[i, joint])[:int(won[i].sum())]] = 1.
                    w[i] = worth(rng.permutation(made) if shuffled else made)
                g = torch.from_numpy(w) @ tries
                return float(g @ way[joint] / g.norm())  # Both are gradients of a loss whose fall makes the winners' push likelier, so above 0 is the right way.
            lot = [along(True) for _ in range(300)]
            print(f'{which:5} decisions, joint {joint}: the tries\' gradient along the true one {along(False):+.4f}, chance {np.percentile(lot, 2.5):+.4f} to {np.percentile(lot, 97.5):+.4f}')
    real = torch.from_numpy(np.array([r['worth'] for r in rows])) @ tries
    print('the real outcome along the six:', [round(float(real @ way[j] / real.norm()), 4) for j in range(6)], '(what the robot tasks want of each joint is not known; only for the size)')
    print('STEER DONE', flush=True)


if __name__ == '__main__':
    dict(take=take, show=show)[sys.argv[1]](*sys.argv[2:])
