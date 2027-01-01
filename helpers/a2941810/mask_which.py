"""Which piece does the mask mark: the told one, or just the one between the fingers? For the coordinator, Dec 26. CPU for the model, the renderer as in training.
usage: mask_which.py pieces | predict WEIGHTS | read"""
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = [__import__('os').environ['CODES'] + '/code-mask/src']
import numpy as np

ROOT = Path(os.environ['LEGO_ROOT'])
OUT = ROOT / 'outputs/scratch-a2941810'
SETS = {'held': ('round-1-evaluation', 160), 'train': ('round-4-B', 320)}


def pieces():
    from so101.control_model.dense_wrist import LiveWristScene
    from so101.sft_view import SftView, current

    for name, (folder, count) in SETS.items():
        rows, store, found, scene = pickle.loads((OUT / f'mask-{name}.pkl').read_bytes())[:count], ROOT / 'data/corrections' / folder / 'sft', [], None
        view = SftView(store / 'revisions' / current(store))
        where = {row['recording_sha256']: row['trajectory'] for row in view.report['recordings'].values()}
        for _, key, sample in rows:
            sha, frame = key.rsplit(':', 1)
            t, frame = view.trajectory(where[sha]), int(frame)
            scene = scene or LiveWristScene(t, samples=256)
            scene.bind_trajectory(t)
            scene._show()
            seen = {i: scene.renderer.visible(scene._bodies[[frame]], scene._links[[frame]], i)[0][0][0] for i in range(scene._bodies.shape[1])}
            told = scene.target_index
            assert (seen[told] == sample['target_mask'].numpy()).mean() > .999, key  # The picture was made from the same pose.
            keep = [i for i in seen if seen[i].sum() >= 12 or i == told]
            found.append((told, keep, np.packbits(np.stack([seen[i] for i in keep]), axis=-1)))
        (OUT / f'pieces-{name}.pkl').write_bytes(pickle.dumps(found))
        print(name, len(found), 'pieces in view', np.percentile([len(f[1]) for f in found], [10, 50, 90]), flush=True)


def predict(weights):
    import torch
    from torch.utils.data import default_collate
    from so101 import train_entity_sim as t
    from so101.control_model.mask_head import attach_mask_head
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

    torch.set_num_threads(2)
    where = ROOT / 'outputs' / weights
    policy, config, _ = load_entity_checkpoint(where, 'cpu')
    head, kept = attach_mask_head(policy, torch.load(where / 'mask_head.pt', map_location='cpu')), []
    policy.float().eval()
    head.register_forward_hook(lambda m, a, o: kept.append(o.half()))
    rows = pickle.loads((OUT / 'mask-held.pkl').read_bytes())
    for low in range(0, len(rows), 8):
        batch = default_collate([s for _, _, s in rows[low:low + 8]])
        batch['images'] = batch['images'].float().div_(255)
        torch.manual_seed(low)
        with torch.no_grad():
            t.supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=8)
    np.save(OUT / 'mask-held-logits.npy', torch.cat(kept).numpy())
    print('predicted', flush=True)


def read():
    import cv2
    rows, logits = pickle.loads((OUT / 'mask-held.pkl').read_bytes()), np.load(OUT / 'mask-held-logits.npy')
    unpack = lambda bits: np.unpackbits(bits, axis=-1).reshape(-1, 240, 320).astype(bool)
    held, train = (pickle.loads((OUT / f'pieces-{n}.pkl').read_bytes()) for n in ('held', 'train'))

    def away(masks, x, y):
        """From the point to the nearest visible pixel of each piece."""
        yy, xx = np.mgrid[:240, :320]
        d = np.hypot(xx - x, yy - y)
        return np.array([d[m].min() if m.any() else 1e9 for m in masks])
    # The rule's point: the one that is right most often in training pictures, so that the rule gets its best chance.
    seen = [(keep.index(told), unpack(bits)) for told, keep, bits in train if unpack(bits)[keep.index(told)].any()]
    grid = [(np.mean([away(masks, x, y).argmin() == told for told, masks in seen[::2]]), x, y) for x in range(100, 230, 10) for y in range(100, 240, 10)]
    share, x, y = max(grid)
    print(f'the rule\'s point: x {x}, y {y}, right in {share:.0%} of {len(seen[::2])} training pictures; in the others {np.mean([away(m, x, y).argmin() == t for t, m in seen[1::2]]):.0%}')
    table = []
    for i, (told, keep, bits) in enumerate(held):
        masks, told = unpack(bits), keep.index(told)
        if masks[told].sum() < 12:
            continue
        found = cv2.resize((logits[i] > 0).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST).astype(bool)
        on = np.array([(found & m).sum() for m in masks]) / max(found.sum(), 1)
        d = away(masks, x, y)
        near = (np.array([away([m], *np.argwhere(masks[told])[:, ::-1].mean(0))[0] for j, m in enumerate(masks) if j != told]) < 40).sum()
        overlap = (found & masks[told]).sum() / (found | masks[told]).sum()
        table.append((rows[i][0][1], d[told], len(masks) - 1, near, bool(found.any() and on.argmax() == told and on.max() > .3), d.argmin() == told, overlap, bool(not found.any()), masks[told].sum()))
    kind, dist, others, near, model, rule, overlap, empty, area = map(np.array, zip(*table))
    n = len(table)
    print(f'{n} pictures; model marks the told piece {model.mean():.0%}, nothing {empty.mean():.0%}, another {(~model & ~empty).mean():.0%} | rule {rule.mean():.0%} | both right {(model & rule).sum()}, only the model {(model & ~rule).sum()}, only the rule {(~model & rule).sum()}, neither {(~model & ~rule).sum()}')

    def line(name, own):
        if own.any():
            print(f'   {name:46} n {own.sum():3} | model {model[own].mean():4.0%} | rule {rule[own].mean():4.0%} | overlap {overlap[own].mean():.2f}')
    print('told piece from the finger gap, pixels')
    for low, high in ((0, 1), (1, 15), (15, 40), (40, 80), (80, 400)):
        line(f'{low} to {high}', (dist >= low) & (dist < high))
    print('other pieces in view')
    for low, high in ((0, 4), (4, 8), (8, 14), (14, 99)):
        line(f'{low} to {high - 1}', (others >= low) & (others < high))
    print('other pieces within 40 pixels of its middle')
    for low, high in ((0, 1), (1, 2), (2, 4), (4, 99)):
        line(f'{low} to {high - 1}', (near >= low) & (near < high))
    line('another piece is nearer to the gap than the told one', ~rule)
    print('moment')
    for k in np.unique(kind):
        line(k, kind == k)


if __name__ == '__main__':
    {'pieces': pieces, 'read': read}[sys.argv[1]]() if sys.argv[1] != 'predict' else predict(sys.argv[2])
