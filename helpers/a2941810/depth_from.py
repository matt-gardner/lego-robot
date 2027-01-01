"""From what does the depth answer take the distance: the picture or the plan? Held-back distance sets, at five noise levels of the plan: 1 = nothing but noise, 0 = the plan in full. Once with the RIGHT plan (as in the lessons), once with the model's OWN plan (as in the plays). GPU, ~3 min. usage: depth_from.py WEIGHTS"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import byheart as b
import held_check as h


def main(weights):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    rows = [r for r in (r for f in h.STATES for r in pickle.loads((h.W / f).read_bytes()))][::2]  # The first moment of every answer.
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    policy, model, config = BatchPolicy(loaded, 'mps', sizes=(4,)), loaded[0].model, loaded[0].config
    shape, levels = (config.chunk_size, config.max_action_dim), (1., .75, .5, .25, .02)
    said = {(who, t): [] for who in ('right', 'own') for t in levels}
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            noise = torch.randn((1, *shape), generator=torch.Generator().manual_seed(0)).expand(len(own), *shape).to('mps')
            right = torch.zeros((len(own), *shape), device='mps')
            told = torch.tensor(np.array([np.asarray(r['sample']['actions'], np.float32) for r in own]), device='mps')
            right[:, :, :told.shape[2]] = told
            plan = model.sample_actions_entity(*seen, noise=noise, return_tracking=False)[0]
            for who, a in (('right', right), ('own', plan)):
                for t in levels:
                    d = model.forward_entity(*seen[:5], a.to(noise), *seen[5:], noise=noise, time=torch.full((len(own),), t, device='mps'))[2].float().exp().cpu().numpy() * 1e3
                    said[who, t] += [float(d[i, :3, r['first']].mean()) for i, r in enumerate(own)]
    depth, group = np.array([r['depth'] for r in rows]), np.array([r['set'] for r in rows])
    inner = lambda v: v - np.array([v[group == g].mean() for g in group])
    print(weights, len(rows), 'moments')
    for (who, t), v in said.items():
        v, x = np.array(v), inner(depth)
        far = depth >= 95
        print(f'{who:6} plan, noise {t:4}: slope {float((x * inner(v)).sum() / (x * x).sum()):.2f} | typical error {np.median(abs(v - depth)):.1f} mm | beyond 95 mm {np.median((v - depth)[far]):+.1f} mm')
    Path(h.W / f"depth-from-{weights.replace('/', '-')}.json").write_text(json.dumps({f'{w} {t}': v for (w, t), v in said.items()}))


if __name__ == '__main__':
    main(sys.argv[1])
