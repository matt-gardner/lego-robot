"""Do the turned pictures reach the model, and where does the lie get lost (coordinator, 06:42Z)? 20 pairs of lies of the same moment, one noise, processor. usage: lie_reach.py WEIGHTS [PAIRS=20] [GROUP='V turned']
Per pair: the picture at the network's input, what the picture part gives, what the language model makes of it, the whole plan. For comparison: grey picture, another pile's picture, and only the box exchanged. Then the predicted mask against the true one."""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

import lie_probe as l
from lerobot.policies.common.vla_utils import make_att_2d_masks
from so101.control_model.mask_head import attach_mask_head
from so101.control_model.simulation_dataset import TASK_PROMPTS
from so101.train_entity_sim import supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints, encode_joints
from so101.off_path import robot_geometry
from torch.utils.data import default_collate

where, count, group = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20, sys.argv[3] if len(sys.argv) > 3 else 'V turned'
rows = pickle.loads(l.FILE.read_bytes())
by = defaultdict(list)
for i, r in enumerate(rows):
    if r['group'] == group and r['sample']['entity_box'].any(0)[7]:
        by[r['scene']].append(i)
rng, pairs, piles = np.random.default_rng(5), [], set()
for name in rng.permutation(sorted(by)):
    best = max(((abs(l.between(rows[a]['need'], rows[b]['need'])), a, b) for a in by[name] for b in by[name] if a < b), default=(0,))
    if best[0] >= 25 and (rows[best[1]]['pile'] not in piles or len(pairs) >= 14):
        pairs.append(best[1:]), piles.add(rows[best[1]]['pile'])
    if len(pairs) == count:
        break
A, B = [rows[a] for a, _ in pairs], [rows[b] for _, b in pairs]
print(len(pairs), 'pairs on', len(piles), 'piles; needed turns differ by', np.median([abs(l.between(a['need'], b['need'])) for a, b in zip(A, B)]).round(), 'degrees; pixels of the piece in the 320 x 240 picture:', np.percentile([r['pixels'] for r in A + B], (10, 50, 90)).round().tolist())
loaded = l.model_of(where, 'cpu')
policy, config, st = loaded
model, kept = policy.model, {}
model.vlm_with_expert.get_vlm_model().connector.register_forward_hook(lambda m, i, o: kept.update(patches=i[0].detach().float().numpy(), tokens=o.detach().float().numpy()))
head = attach_mask_head(policy, torch.load(l.ROOT / 'outputs' / where / 'mask_head.pt', map_location='cpu'))
masks = []
head.register_forward_hook(lambda m, a, o: masks.append(o.detach().float().numpy()))
robot = robot_geometry(str(next((l.ROOT / 'data/robot').glob('robot-*.json'))))


def look(some):
    out = defaultdict(list)
    for low in range(0, len(some), 5):
        part = some[low:low + 5]
        inputs = l.observation(loaded, part, 'cpu')
        out['input'].append(inputs[0][0].float().numpy())
        with torch.no_grad():
            prefix, pad, attention, _ = model._prefix_with_entities(*inputs)
            (seen, _), _ = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
        out['patches'].append(kept['patches'][-len(part):]), out['tokens'].append(kept['tokens'][-len(part):]), out['read'].append((seen * pad[..., None]).float().numpy())
        chunks = l.ways(loaded, part, np.full((len(part), 1), 77), 'cpu')[0]
        plan = np.array([decode_joints(decode_actions(c, encode_joints(r['applied'], r['limits']).astype(np.float32), st), r['limits']) for c, r in zip(chunks, part)])
        out['plan'].append(plan)
    return {k: np.concatenate(v) for k, v in out.items()}


def with_(r, **changes):
    return dict(r, sample=dict(r['sample'], **changes))


half = len(pairs) // 2
a, b = look(A), look(B)
grey = look([with_(r, images=np.full_like(r['sample']['images'], 128)) for r in A])
other = look([with_(r, images=A[(i + half) % len(A)]['sample']['images']) for i, r in enumerate(A)])
box = look([with_(r, entity_box=q['sample']['entity_box']) for r, q in zip(A, B)])
picture = look([with_(r, images=q['sample']['images']) for r, q in zip(A, B)])
wanted = [np.array([r['wanted'] for r in some]) for some in (A, B)]
print('input picture', a['input'].shape, 'values', a['input'].min().round(2), 'to', a['input'].max().round(2), '| tokens', a['tokens'].shape, '| read', a['read'].shape)
print('input picture, share of values that differ by over 5% between the two lies:', np.mean(np.abs(a['input'] - b['input']) > .1, axis=(1, 2, 3)).round(3).tolist())
length = lambda x: np.sqrt((x.reshape(len(x), -1) ** 2).sum(1))
for name in ('patches', 'tokens', 'read'):
    size = length(a[name] - a[name].mean(0))  # How far pictures of different piles lie apart.
    print(f'{name:8} change against the usual distance between piles: other lie {np.median(length(a[name] - b[name]) / size):.3f} | grey {np.median(length(a[name] - grey[name]) / size):.3f} | another pile\'s picture {np.median(length(a[name] - other[name]) / size):.3f} | only the box of the other lie {np.median(length(a[name] - box[name]) / size):.4f}')
hand = lambda plan: np.array([1e3 * np.asarray(robot.hand(q[44])) for q in plan])


def change(name, one, two):
    d = np.degrees(np.abs(one - two))[:, :45]
    print(f'plan, {name:46} largest joint change in 1.5 s, median {np.median(d[..., :5].max((1, 2))):6.2f} deg (most {d[..., :5].max():.1f}) | roll {np.median(d[..., 4].max(1)):6.2f} | jaws {np.median(d[..., 5].max(1)):6.2f} | hand after 1.5 s {np.median(np.linalg.norm(hand(one) - hand(two), axis=1)):5.1f} mm')


change('the planner, other lie', *wanted)
change('model, other lie (picture and box)', a['plan'], b['plan'])
change('model, only the picture of the other lie', a['plan'], picture['plan'])
change('model, only the box of the other lie', a['plan'], box['plan'])
change('model, grey picture', a['plan'], grey['plan'])
change("model, another pile's picture", a['plan'], other['plan'])


def marked(some):
    """The head's mask with the same, empty actions for both lies, so that they tell it nothing."""
    masks.clear()
    for low in range(0, len(some), 5):
        samples = [dict(r['sample'], images=torch.from_numpy(np.asarray(r['sample']['images'])), actions=np.zeros((50, 6), np.float32), action_is_pad=np.zeros(50, bool), entity_box_valid=np.zeros(4, bool), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool),
                        entity_camera_position=np.zeros((4, 3), np.float32), future_box=np.zeros((50, 4, 8), np.float32), future_box_known=np.zeros((50, 4), np.float32), **{f'future_{k}': np.zeros((50, 4), np.float32) for k in ('visibility', 'depth_m')},
                        **{f'future_{k}': np.zeros((50, 4), bool) for k in ('depth_valid', 'center_valid', 'shape_valid')}, task=TASK_PROMPTS['grasp']) for r in some[low:low + 5]]
        batch = default_collate(samples)
        batch['images'] = batch['images'].float() / 255
        torch.manual_seed(5)
        with torch.no_grad():
            supervised_batch_losses(policy, batch, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=6)
    return np.concatenate(masks)[:len(some)] > 0


def true_mask(r):
    keep = {}
    from so101.control_model import seen_command
    usual, folder = seen_command.box_of_pixels, None
    for base in ('grasp-turned-piece-20261226', 'EVALUATION-ONLY-grasp-turned-piece-20261225'):
        path = l.P / 'corrections' / base / 'trajectories' / r['pile'] / r['id']
        folder = path if path.exists() else folder
    seen_command.box_of_pixels = lambda mask, least=1: keep.update(mask=mask) or usual(mask, least)
    try:
        t = l.opened(folder)
        frame = l.frame_of(folder, t.doc['correction']['decision_tick'])
        l.visible_box(t, np.asarray(t['body_poses_xyz_wxyz'][frame]), np.asarray(t['arm_poses_xyz_wxyz'][frame]))
    finally:
        seen_command.box_of_pixels = usual
    return keep['mask'].reshape(96, 5, -1)[:, 2].reshape(96, 320)[:, [int(2.5 * x + 1) for x in range(128)]] if False else keep['mask'][np.ix_((np.arange(96) * 2.5 + 1).astype(int), (np.arange(128) * 2.5 + 1).astype(int))]


def lean(mask):
    """Direction of the longer side in degrees, and how much longer it is."""
    y, x = np.nonzero(mask)
    if len(x) < 6:
        return np.nan, 1.
    values, ways = np.linalg.eigh(np.cov(np.stack([x, y]) * 1.))
    return float(np.degrees(np.arctan2(ways[1, 1], ways[0, 1]))), float(np.sqrt(values[1] / max(values[0], 1e-6)))


try:
    ma, mb, ta, tb = marked(A), marked(B), [true_mask(r) for r in A], [true_mask(r) for r in B]
    over = lambda x, y: (x & y).sum() / max((x | y).sum(), 1)
    print('mask, overlap with the true one: own lie', np.median([over(m, t) for m, t in zip([*ma, *mb], [*ta, *tb])]).round(2), '| the true mask of the OTHER lie', np.median([over(m, t) for m, t in zip([*ma, *mb], [*tb, *ta])]).round(2), '| the two true ones with each other', np.median([over(x, y) for x, y in zip(ta, tb)]).round(2))
    leans = [(lean(m1), lean(m2), lean(t1), lean(t2)) for m1, m2, t1, t2 in zip(ma, mb, ta, tb)]
    long = [(l.between(p[0], q[0]), l.between(s[0], u[0])) for p, q, s, u in leans if min(s[1], u[1]) > 1.25 and not np.isnan(p[0] + q[0]) and 10 <= abs(l.between(s[0], u[0])) <= 75]
    if long:
        print('mask, long pieces:', len(long), 'pairs; the predicted outline turns by', np.median([x / y for x, y in long]).round(2), 'of what the true one does; each', [round(x / y, 2) for x, y in long])
except Exception as error:
    import traceback
    traceback.print_exc()
