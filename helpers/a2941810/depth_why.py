"""WHY IS THE DEPTH ANSWER SHORT (262ce8a1, Jan 1 16:55Z)? Two kinds of reason, on the 407 states of learn_check.py, kept by pile for every fit.
(a) READ OR NOT: a ridge probe for the log depth of the told piece at row 1, from
      pose      joints and the told direction only (no picture): what the arm's place alone gives away
      picture   the picture tokens as they leave the encoder's connector, averaged over the piece's own pixels, and over the whole picture, beside the pose
      expert    what the action part holds at row 1 when it has only noise for actions (time 1), i.e. before any plan
    390 against 1,300.
(b) TAUGHT TO ECHO: the depth answer is read from the action tokens. In a lesson those hold the PLANNER's actions with noise, at a random time; in a play the model's own.
      with the planner's actions | with its own plan | with noise only (time 1) | with the planner's actions of ANOTHER distance of the same set (the nearest and the farthest swapped)
FIXED BEFORE MEASURING (never-taught states): "echo" if with the planner's actions the slope within sets is at least .25 higher than with noise only AND swapping the actions moves the answer by at least a third of the difference between the two true depths.
"The picture carries it, unread" if the picture probe's typical error at 90-120 mm is at most two thirds of the model's own (noise only).
usage: depth_why.py ask WEIGHTS | show WEIGHTS ..."""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b
import learn_check as L

W = Path(__file__).parent


def ask(weights):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    rows, loaded = list(L.states()), load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    policy, model, config = BatchPolicy(loaded, sizes=(4,)), loaded[0].model, loaded[0].config
    of = {}
    for i, r in enumerate(rows):
        r['first'] = list(r['sample']['roles']).index('object')
        r['true'] = float(np.asarray(r['sample']['future_depth_m'])[0, r['first']])
        r['pile'] = r['name'].split('/')[0]
        of.setdefault((r['set'], r['group']), []).append(i)
    other = list(range(len(rows)))
    for own in of.values():
        own.sort(key=lambda i: rows[i]['true'])
        for k, i in enumerate(own):
            other[i] = own[-1 - k]
    size = config.chunk_size, config.max_action_dim
    full = lambda a: np.pad(np.asarray(a, np.float32)[:, :size[1]], ((0, 0), (0, max(0, size[1] - np.asarray(a).shape[1]))))
    kept = []
    model_out = []
    hook = model._tracking_predictions

    def tap(suffix_out, *args, **more):
        model_out.append(suffix_out[:, 0].detach().float().cpu().numpy())
        return hook(suffix_out, *args, **more)
    model._tracking_predictions = tap

    def answer(seen, actions, when):
        """The model's answers given these actions at this time (actions and noise alike, so the time only tells the model how noisy they are)."""
        return model.forward_entity(*seen[:5], actions, *seen[5:], noise=actions, time=torch.full((len(actions),), when, device='mps'))[2].float().exp().cpu().numpy()[:, 0]
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            noise = torch.cat([torch.randn((1, *size), generator=torch.Generator().manual_seed(k)) for k in range(4)]).to('mps')
            planner, swapped = (torch.from_numpy(np.stack([full(rows[j]['sample']['actions']) for j in some])).to('mps') for some in (range(low, low + len(own)), other[low:low + 4]))
            found = {}
            found['planner'], found['swapped'] = answer(seen, planner, 0.), answer(seen, swapped, 0.)
            model_out.clear()
            alone = [answer(seen, noise[k:k + 1].expand(len(own), -1, -1), 1.) for k in range(4)]
            expert = np.mean(model_out, 0)
            found['noise only'] = np.exp(np.mean(np.log(alone), 0))
            plan, _, depth, _ = model.sample_actions_entity(*seen, noise=noise[:1].expand(len(own), -1, -1))
            found['own plan'] = depth.float().exp().cpu().numpy()[:, 0]
            tokens = model.vlm_with_expert.embed_image(seen[0][0]).float().cpu().numpy()
        for i, r in enumerate(own):
            side = int(round(tokens.shape[1] ** .5))
            mask = np.asarray(r['sample']['target_mask'], float).squeeze()
            mask = np.pad(mask, ((mask.shape[1] - mask.shape[0], 0), (0, 0)))  # As resize_with_pad: made square at the top.
            blocks = np.array([[part.mean() for part in np.array_split(line, side, 1)] for line in np.array_split(mask, side, 0)]).ravel()
            share = blocks / blocks.sum() if blocks.sum() > 0 else np.full(side ** 2, side ** -2.)
            box = np.asarray(r['sample']['entity_box'])
            kept.append(dict(name=r['name'], set=r['set'], pile=r['pile'], group=r['group'], true=r['true'], other=rows[other[low + i]]['true'], row=r['row'], way=1e3 * float(np.linalg.norm(r['hand'] - r['now'])), seen=float(mask.mean()),
                             said={k: float(v[i, r['first']]) for k, v in found.items()}, pose=np.r_[np.asarray(r['sample']['history_state'])[-1].ravel(), box[r['first']].ravel()], piece=share @ tokens[i], whole=tokens[i].mean(0), expert=expert[i]))
    (W / f"depth-why-{weights.replace('/', '-')}.pkl").write_bytes(pickle.dumps(kept))
    print('ASKED', len(kept), flush=True)


def probe(x, y, piles):
    """Every pile foretold by a fit without it; the strength of the ridge chosen on a third split inside."""
    def fit(a, t, strength):
        mid, width = a.mean(0), a.std(0) + 1e-6
        z = (a - mid) / width / a.shape[1] ** .5
        k = z @ z.T
        w = np.linalg.solve(k + strength * np.eye(len(z)), t - t.mean())
        return lambda q: ((q - mid) / width / a.shape[1] ** .5) @ (z.T @ w) + t.mean()
    names = np.array(sorted(set(piles)))
    fold = {p: i % 8 for i, p in enumerate(np.random.default_rng(0).permutation(names))}
    of, said = np.array([fold[p] for p in piles]), np.zeros(len(y))
    for f in range(8):
        out, inner = of == f, of == (f + 1) % 8
        rest = ~out & ~inner
        best = min((1e-3, 1e-2, .1, 1.), key=lambda s: np.mean((fit(x[rest], y[rest], s)(x[inner]) - y[inner]) ** 2))
        said[out] = fit(x[~out], y[~out], best)(x[out])
    return said


def show(*names):
    for name in names:
        rows = [r for r in pickle.loads((W / f"depth-why-{name.replace('/', '-')}.pkl").read_bytes()) if r['true'] > 0]
        true, piles, group = np.array([r['true'] for r in rows]), [r['pile'] for r in rows], np.array([r['group'] for r in rows])
        x = {k: np.array([r[k] for r in rows], float) for k in ('pose', 'piece', 'whole', 'expert')}
        said = {k: np.array([r['said'][k] for r in rows]) for k in ('planner', 'swapped', 'noise only', 'own plan')}
        unit = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6) / a.shape[1] ** .5
        pose = unit(x['pose'])
        made = {'pose': pose, 'picture + pose': np.c_[unit(x['piece']), unit(x['whole']), pose], 'expert': x['expert'], 'picture alone': np.c_[unit(x['piece']), unit(x['whole'])]}
        said.update({f'probe {k}': np.exp(probe(v, np.log(true), piles)) for k, v in made.items()})
        print('==', name)
        for g in ('untaught', 'taught'):
            sets = {}
            for i, r in enumerate(rows):
                if r['group'] == g:
                    sets.setdefault(r['set'], []).append(i)
            far = (group == g) & (true >= .09) & (true < .12)
            near = (group == g) & (true >= .06) & (true < .09)
            for k, v in said.items():
                slopes = [np.polyfit(true[i], v[i], 1)[0] for i in map(np.array, sets.values()) if len(i) >= 3 and np.ptp(true[i]) > .015]
                off = v / true - 1
                print(f'  {g:8} {k:20} slope within {len(slopes)} sets {np.median(slopes):.2f} ({np.percentile(slopes, 25):.2f} to {np.percentile(slopes, 75):.2f}) | 90-120 mm: {far.sum()} states, off {100 * np.median(off[far]):+.1f}%, typical error {1e3 * np.median(abs(v - true)[far]):.1f} mm | 60-90 mm: off {100 * np.median(off[near]):+.1f}%, error {1e3 * np.median(abs(v - true)[near]):.1f} mm')
            pair = [i for i, r in enumerate(rows) if r['group'] == g and abs(r['other'] - r['true']) > .015]
            moved = [(said['swapped'][i] - said['planner'][i]) / (rows[i]['other'] - rows[i]['true']) for i in pair]
            print(f'  {g:8} actions of another distance move the answer by {np.median(moved):.2f} of the difference ({np.percentile(moved, 25):.2f} to {np.percentile(moved, 75):.2f}), {len(pair)} states')


if __name__ == '__main__':
    dict(ask=ask, show=show)[sys.argv[1]](*sys.argv[2:])
