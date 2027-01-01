"""mask_fit.py on the GPU, from step 670: what the action part already knows of the told piece's pixels, and how hard mask, depth and box pull on the action part and on the image parts.
usage: mask_fit_gpu.py WEIGHTS STEPS GROUPS"""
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
from so101.control_model.image_parts import open_image_parts
from so101.control_model.mask_head import MaskHead, attach_mask_head, mask_losses, mask_target
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

ROOT, D = Path(os.environ['LEGO_ROOT']), 'mps'
OUT = ROOT / 'outputs/scratch-a2941810'
torch.mps.set_per_process_memory_fraction(26e9 / torch.mps.recommended_max_memory())
train, held = (pickle.loads((OUT / f'mask-{name}.pkl').read_bytes()) for name in ('train', 'held'))
policy, config, _ = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[1], D)
policy.train()
model = policy.model
model.vlm_with_expert.lm_expert.float()
model.box_to_base = .78
images = open_image_parts(model, 4)
torch.manual_seed(0)
head = attach_mask_head(policy)


def batch_of(rows):
    batch = default_collate([s for _, _, s in rows])
    batch['images'] = batch['images'].float().div_(255)
    return batch


class Stop(Exception):
    pass


def features(rows, blank=False):
    """What the head reads, as in training: the action part looks at the true future with noise."""
    kept = []

    def take(module, args):
        kept.append([a.detach().half() for a in args])
        raise Stop
    hook = head.register_forward_pre_hook(take)
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            torch.manual_seed(i)
            batch = batch_of(rows[i:i + 8])
            if blank:
                batch['images'] = torch.zeros_like(batch['images'])
            try:
                t.supervised_batch_losses(policy, batch, config, D, 'blind', False, 1., 1., 1., .1, micro_batch_size=8)
            except Stop:
                pass
    hook.remove()
    return [torch.cat(parts) for parts in zip(*kept)]


def score(head, parts, rows):
    truth = (mask_target(torch.stack([s['target_mask'] for _, _, s in rows])) > .5).numpy()
    with torch.no_grad():
        found = torch.cat([head(*[p[i:i + 32].float() for p in parts]) for i in range(0, len(rows), 32)]).cpu().numpy() > 0
    both, either, area = (found & truth).sum((1, 2)), (found | truth).sum((1, 2)), truth.sum((1, 2))
    seen = area > 0
    overlap, small = both[seen] / either[seen], area[seen] < np.median(area[seen])
    return dict(overlap=round(overlap.mean(), 3), median=round(float(np.median(overlap)), 3), smaller_half=round(overlap[small].mean(), 3), wrong_place=round(float((overlap < .05).mean()), 3),
                marks_when_absent=round(float((found.sum((1, 2))[~seen] > 20).mean()), 3) if (~seen).any() else None, seen=int(seen.sum()))


began = time.time()
fit, test, dark = features(train), features(held), features(held, blank=True)
print(time.strftime('%T'), 'features', [tuple(p.shape) for p in fit], round(time.time() - began), 's', flush=True)
target = mask_target(torch.stack([s['target_mask'] for _, _, s in train])).to(D)
for name in ('blind', 'asks the action part'):
    torch.manual_seed(1)
    if name == 'blind':
        fresh = MaskHead(fit[0].shape[2], fit[1].shape[2], fit[2].shape[2]).to(D)
        use, look = [*fit[:2], torch.zeros_like(fit[2])], [*test[:2], torch.zeros_like(test[2])]
    else:
        fresh, use, look = head, fit, test
    optimizer, rng = torch.optim.AdamW(fresh.parameters(), lr=1e-3, weight_decay=0.), np.random.default_rng(0)
    for step in range(1, int(sys.argv[2]) + 1):
        for group in optimizer.param_groups:
            group['lr'] = 1e-3 * min(1, step / 50) * (1 - .9 * step / int(sys.argv[2]))
        pick = torch.from_numpy(rng.choice(len(train), 32, replace=False)).to(D)
        loss = mask_losses(fresh(*[p[pick].float() for p in use]), target[pick]).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh.parameters(), 10)
        optimizer.step()
        if step % 100 == 0:
            print(time.strftime('%T'), name, step, round(float(loss.detach()), 3), 'other piles', score(fresh, look, held), 'fitted', score(fresh, [p[:160] for p in use], train[:160])['overlap'], flush=True)
turned = torch.roll(torch.arange(len(held)), 1).to(D)
print('question of another window', score(head, [test[0], test[1], test[2][turned]], held))
print('picture blank', score(head, dark, held), flush=True)
torch.save(head.state_dict(), OUT / 'mask-head-fitted.pt')
del fit, test, dark, use, look
torch.mps.empty_cache()

action = [p for n, p in model.named_parameters() if n.startswith(('vlm_with_expert.lm_expert', 'action_in_proj', 'action_out_proj', 'action_time_mlp')) and p.requires_grad]
image = list(images.values())
names, single, total = ('action', 'box', 'depth, .8 at beta .02', 'visibility', 'mask'), {}, {}
model.mask_to_base = 1.
order = np.random.default_rng(3).permutation(len(train))
for b in range(int(sys.argv[3])):
    torch.manual_seed(b)
    rows = [train[i] for i in order[8 * b:8 * b + 8]] if b % 2 else [held[i] for i in np.random.default_rng(b).choice(len(held), 8, replace=False)]
    losses = t.supervised_batch_losses(policy, batch_of(rows), config, D, 'blind', False, 1., 1., 1., .1, micro_batch_size=8, depth=(.02, .8, 1.))[0]
    terms = dict(zip(names, (losses['action_loss'] + losses['padding_loss'], losses['box_loss'], .8 * losses['depth_loss'], .1 * losses['visibility_loss'], losses['mask_loss'])))
    for i, n in enumerate(names):
        found = torch.autograd.grad(terms[n], action + image, retain_graph=i < len(names) - 1, allow_unused=True)
        found = [(g if g is not None else torch.zeros_like(p)).flatten().float().cpu() for g, p in zip(found, action + image)]
        for part, own in (('action', found[:len(action)]), ('image', found[len(action):])):
            g = torch.cat(own)
            single.setdefault((part, n), []).append(float(g.norm()))
            total[part, n] = total[part, n] + g if (part, n) in total else g
for part in ('action', 'image'):
    a = total[part, 'action']
    print('INTO THE', part.upper(), 'PART, share of the action loss')
    for n in names:
        g = total[part, n]
        print(f"   {n:24} of 8 windows {np.mean(np.array(single[part, n]) / single[part, 'action']):.2f} | together {float(g.norm() / a.norm()):.2f} | cosine {float(g @ a / g.norm() / a.norm()):+.2f}")
    for share in (0, .05, .1, .2, .3, .5, 1):
        print('   mask at', share, 'depth and mask', round(float((total[part, names[2]] + share * total[part, 'mask']).norm() / a.norm()), 2), 'all together', round(float((total[part, 'box'] + total[part, names[2]] + total[part, 'visibility'] + share * total[part, 'mask']).norm() / a.norm()), 2))
