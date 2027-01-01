"""What does the model already know about the told piece's pixels, and how hard does the mask then pull? CPU only; the model itself stays as it is.
1. Fits only the mask head on fixed features (once with the action part's features, once without: "blind", the control that cannot know which piece is meant).
2. Scores on windows of other piles: overlap, edge, with another window's question ("swapped") and picture blank.
3. Gradient of the mask, box, depth into the action part beside the action's, with the fitted head.
usage: mask_fit.py WEIGHTS STEPS GROUPS"""
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101 import train_entity_sim as t
from so101.control_model.mask_head import MaskHead, attach_mask_head, mask_losses, mask_target
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

ROOT = Path(os.environ['LEGO_ROOT'])
OUT = ROOT / 'outputs/scratch-a2941810'
torch.set_num_threads(6)
train, held = (pickle.loads((OUT / f'mask-{name}.pkl').read_bytes()) for name in ('train', 'held'))
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[1], 'cpu')
policy.float().train()
model = policy.model
model.box_to_base = .78
torch.manual_seed(0)
head = attach_mask_head(policy)


def batch_of(rows):
    batch = default_collate([s for _, _, s in rows])
    batch['images'] = batch['images'].float().div_(255) if batch['images'].dtype == torch.uint8 else batch['images']
    return batch


def features(rows, blank=False):
    """What the head reads, as in training: the action part looks at the true future with noise."""
    kept = []

    class Stop(Exception):
        pass

    def take(module, args):
        kept.append([a.detach().half() for a in args])
        raise Stop
    hook = head.register_forward_pre_hook(take)
    try:
        with torch.no_grad():
            for i in range(0, len(rows), 16):
                torch.manual_seed(i)
                batch = batch_of(rows[i:i + 16])
                if blank:
                    batch['images'] = torch.zeros_like(batch['images'])
                try:
                    t.supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=16)
                except Stop:
                    pass
    finally:
        hook.remove()
    return [torch.cat(parts) for parts in zip(*kept)]


def score(head, parts, rows):
    truth = mask_target(torch.stack([s['target_mask'] for _, _, s in rows])) > .5
    with torch.no_grad():
        found = torch.cat([head(*[p[i:i + 32].float() for p in parts]) for i in range(0, len(rows), 32)]) > 0
    both, either = (found & truth).sum((1, 2)).numpy(), (found | truth).sum((1, 2)).numpy()
    area = truth.sum((1, 2)).numpy()
    seen = area > 0
    overlap = both[seen] / either[seen]
    small = area[seen] < np.median(area[seen])
    return dict(overlap=round(overlap.mean(), 3), median=round(float(np.median(overlap)), 3), smaller_half=round(overlap[small].mean(), 3), no_overlap=round(float((overlap < .05).mean()), 3),
                false_when_absent=round(float((found.sum((1, 2)).numpy()[~seen] > 20).mean()), 3) if (~seen).any() else None, seen=int(seen.sum()))


began = time.time()
fit, test, dark = features(train), features(held), features(held, blank=True)
print(time.strftime('%T'), 'features', [tuple(p.shape) for p in fit], round(time.time() - began), 's', flush=True)
target = mask_target(torch.stack([s['target_mask'] for _, _, s in train]))
heads = {}
for name in ('asks the action part', 'blind'):
    torch.manual_seed(1)
    if name == 'blind':
        fresh = MaskHead(fit[0].shape[2], fit[1].shape[2], fit[2].shape[2])
        use, look = [*fit[:2], torch.zeros_like(fit[2])], [*test[:2], torch.zeros_like(test[2])]
    else:
        fresh, use, look = head, fit, test
    optimizer, rng = torch.optim.AdamW(fresh.parameters(), lr=1e-3, weight_decay=0.), np.random.default_rng(0)
    for step in range(1, int(sys.argv[2]) + 1):
        for group in optimizer.param_groups:
            group['lr'] = 1e-3 * min(1, step / 50) * (1 - .9 * step / int(sys.argv[2]))
        pick = torch.from_numpy(rng.choice(len(train), 32, replace=False))
        loss = mask_losses(fresh(*[p[pick].float() for p in use]), target[pick]).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh.parameters(), 10)
        optimizer.step()
        if step % 100 == 0 or step == int(sys.argv[2]):
            print(time.strftime('%T'), name, step, round(float(loss.detach()), 3), 'other piles', score(fresh, look, held), 'fitted', score(fresh, [p[:160] for p in use], train[:160])['overlap'], flush=True)
    heads[name] = fresh
turned = torch.roll(torch.arange(len(held)), 1)
print('question of another window', score(head, [test[0], test[1], test[2][turned]], held))
print('picture blank', score(head, dark, held))
torch.save(head.state_dict(), OUT / 'mask-head-fitted.pt')

base = [p for n, p in model.named_parameters() if n.startswith(('vlm_with_expert.lm_expert', 'action_in_proj', 'action_out_proj', 'action_time_mlp')) and p.requires_grad]
names, single, total = ('action', 'box', 'depth, .8 at beta .02', 'visibility', 'mask'), {}, {}
model.mask_to_base = 1.
order = np.random.default_rng(3).permutation(len(held))
for b in range(int(sys.argv[3])):
    torch.manual_seed(b)
    losses = t.supervised_batch_losses(policy, batch_of([held[i] for i in order[8 * b:8 * b + 8]]), config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8, 1.))[0]
    terms = dict(zip(names, (losses['action_loss'] + losses['padding_loss'], losses['box_loss'], .8 * losses['depth_loss'], .1 * losses['visibility_loss'], losses['mask_loss'])))
    for i, n in enumerate(names):
        found = torch.autograd.grad(terms[n], base, retain_graph=i < len(names) - 1, allow_unused=True)
        g = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(found, base)])
        single.setdefault(n, []).append(float(g.norm()))
        total[n] = total[n] + g if n in total else g
    print(time.strftime('%T'), b, {n: round(v[-1], 3) for n, v in single.items()}, flush=True)
a = total['action']
for n in names:
    print(f"{n:24} of 8 windows {np.mean(np.array(single[n]) / single['action']):.2f} | together {float(total[n].norm() / a.norm()):.2f} | cosine with action {float(total[n] @ a / total[n].norm() / a.norm()):+.2f}")
for share in (0, .1, .25, .5, 1):
    print('mask at', share, 'all together', round(float((total['box'] + total[names[2]] + total['visibility'] + share * total['mask']).norm() / a.norm()), 2))
