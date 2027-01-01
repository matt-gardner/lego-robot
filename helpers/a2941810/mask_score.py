"""How well does a trained mask head mark the told piece on other piles? 160 held-out grasp windows, noise fixed. One GPU program or CPU.
Overlap (intersection over union), the edge's error in pixels of the 320 x 240 picture, small and near-square pieces apart; controls: another window's question, blank picture. And a contact sheet.
usage: mask_score.py mps|cpu WEIGHTS-FOLDER [SHEET.png]        the folder holds model.pt and mask_head.pt"""
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask/src']
import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from so101 import train_entity_sim as t
from so101.control_model.mask_head import attach_mask_head, mask_target
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

ROOT, D = Path(os.environ['LEGO_ROOT']), sys.argv[1]
if D == 'mps':
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
held = pickle.loads((ROOT / 'outputs/scratch-a2941810/mask-held.pkl').read_bytes())
where = ROOT / 'outputs' / sys.argv[2]
policy, config, _ = load_entity_checkpoint(where, D)
head = attach_mask_head(policy, torch.load(where / 'mask_head.pt', map_location='cpu'))
policy.eval()
real = head.forward


def run(kind):
    out = []
    for low in range(0, len(held), 8):
        batch = default_collate([s for _, _, s in held[low:low + 8]])
        batch['images'] = batch['images'].float().div_(255) * (kind != 'blank picture')
        head.forward = lambda patches, tokens, action: real(patches, tokens, action.roll(1, 0) if kind == "another window's question" else action)
        torch.manual_seed(low)
        kept = []
        hook = policy.model.mask_head.register_forward_hook(lambda m, a, o: kept.append(o.float().cpu()))
        with torch.no_grad():
            t.supervised_batch_losses(policy, batch, config, D, 'blind', False, 1., 1., 1., .1, micro_batch_size=8)
        hook.remove()
        out.append(kept[0])
    return torch.cat(out)


def edge(a, b):
    """The mean distance between the two outlines, both ways, in pixels of the picture."""
    lines = [m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) for m in (a, b)]
    away = [cv2.distanceTransform(1 - line, cv2.DIST_L2, 5) for line in lines]
    return 2.5 * (away[1][lines[0] > 0].mean() + away[0][lines[1] > 0].mean()) / 2


truth = (mask_target(torch.stack([s['target_mask'] for _, _, s in held])) > .5).numpy()
area = truth.sum((1, 2))
seen = area > 0
square = np.zeros(len(held), bool)
for i in np.flatnonzero(seen):
    (_, (w, h), _) = cv2.minAreaRect(np.argwhere(truth[i])[:, ::-1].astype(np.float32))
    square[i] = min(w, h) > .75 * max(w, h, 1)
groups = {'all': seen, 'smaller half': seen & (area < np.median(area[seen])), 'near-square outline': seen & square, 'longer outline': seen & ~square}
for kind in ('as trained', "another window's question", 'blank picture'):
    logits = run(kind)
    found = logits.numpy() > 0
    overlap = (found & truth).sum((1, 2)) / np.maximum((found | truth).sum((1, 2)), 1)
    print(f'{kind}: marks more than 20 pixels when the piece is out of view: {(found.sum((1, 2))[~seen] > 20).sum()} of {(~seen).sum()}')
    for name, own in groups.items():
        hit = own & (overlap > .05)
        edges = [edge(found[i], truth[i]) for i in np.flatnonzero(hit)]
        print(f'   {name:20} n {own.sum():3} | overlap {overlap[own].mean():.3f} | at the right piece {hit.sum()} of {own.sum()} | there: overlap {overlap[hit].mean() if hit.any() else 0:.3f}, edge off {np.median(edges) if edges else float("nan"):.1f} px')
    if kind == 'as trained':
        good = found, overlap
if len(sys.argv) > 3:
    tiles = []
    for i in np.linspace(0, len(held) - 1, 24).astype(int):
        shown = held[i][2]['images'].numpy()[0].transpose(1, 2, 0).copy()
        for mask, colour in ((truth[i], (0, 255, 0)), (good[0][i], (255, 0, 255))):
            big = cv2.resize(mask.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(shown, cv2.findContours(big, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, colour, 1)
        cv2.putText(shown, f'{held[i][0][1]}: {good[1][i]:.2f}' if seen[i] else f'{held[i][0][1]}: out of view', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(shown)
    cv2.imwrite(sys.argv[3], np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, 24, 6)])[..., ::-1])
