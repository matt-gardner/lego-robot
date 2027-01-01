"""Does the model know WHICH piece is told when it aims wrong? On moments of own attempts (inputs as they were in play).
1) The predicted mask (training-only head) at the moment: on the told piece, on another, on nothing. 2) The told point and box moved to a neighbour: how far do the planned hand and the mask go along?
NOTE: the head has stood still since clean-corrections (fast_mix2 does not train it), the features it reads have moved on. So the right moments and clean-corrections on the same inputs are the measure, not the bare number.
usage: aim_test.py gather MOMENTS.json          CPU: inputs, which piece is at which pixel, the neighbour's numbers -> aim-test.pkl
       aim_test.py run NAME=WEIGHTS [mps|cpu] [ROWS]        -> aim-test/NAME.jsonl
       aim_test.py report NAME ...
MOMENTS: [{round, name, tick, aim: right|wrong, nearest_piece, ...}]"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import lie_probe as l
from so101.trajectory_data import decode_actions, decode_joints, encode_actions, encode_joints

W, P, OUT, FILE = l.W, l.P, l.W / 'aim-test', l.W / 'aim-test.pkl'
DRAWS, LEAST, MARKED = 4, 60, 8  # Noises; pixels (320 x 240) a neighbour must show; pixels (128 x 96) below which the mask marks nothing.


def look(trajectory, bodies, links):
    """[240, 320]: which piece shows at each pixel (-1: none; the arm is left out). As lie_probe.visible_box."""
    from so101.arm_planner import rotation, surface_points
    from so101.control_model.seen_command import FOCAL, HEIGHT, IN_FRONT, WIDTH, camera_frame
    from so101.control_model.seen_scene import wrist_rig
    rig = wrist_rig()
    origin, axes = camera_frame(links[rig['link']], rig)
    depth, piece = np.full((HEIGHT + 40, WIDTH + 40), np.inf), np.full((HEIGHT + 40, WIDTH + 40), -1)
    for index in np.flatnonzero(np.linalg.norm(bodies[:, :3] - origin, axis=1) < .35):
        points = np.asarray(surface_points(trajectory.pile.part_bytes[index], .001), float) @ rotation(bodies[index, 3:]).T + bodies[index, :3]
        seen = (points - origin) @ axes
        seen = seen[seen[:, 2] > IN_FRONT]
        x, y = seen[:, 0] / seen[:, 2] * FOCAL + WIDTH / 2, seen[:, 1] / seen[:, 2] * FOCAL + HEIGHT / 2
        keep = (x > -15) & (x < WIDTH + 15) & (y > -15) & (y < HEIGHT + 15)
        if not keep.any():
            continue
        x, y, z = x[keep], y[keep], seen[keep, 2]
        reach = int(np.ceil(.0005 * FOCAL / z.min()))
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                close = (abs(dx) <= .0005 * FOCAL / z + .3) & (abs(dy) <= .0005 * FOCAL / z + .3)
                a, b, c = np.floor(y[close]).astype(int) + 20 + dy, np.floor(x[close]).astype(int) + 20 + dx, z[close]
                ok = (a >= 0) & (b >= 0) & (a < depth.shape[0]) & (b < depth.shape[1])
                a, b, c = a[ok], b[ok], c[ok]
                order = np.argsort(-c)
                a, b, c = a[order], b[order], c[order]
                nearer = c < depth[a, b]
                depth[a[nearer], b[nearer]], piece[a[nearer], b[nearer]] = c[nearer], index
    return piece[20:-20, 20:-20], origin, axes


def middle(trajectory, bodies, index):
    from so101.arm_planner import surface_points
    from so101.control_model.seen_command import middle_of
    cloud = np.asarray(surface_points(trajectory.pile.part_bytes[index], .002), float)
    return middle_of(bodies[index], (cloud.min(0) + cloud.max(0)) / 2)


def gather(file):
    from so101.control_model.seen_command import box_of_pixels, numbers
    rows, left, off = [], Counter(), []
    attempts = {}
    for m in json.loads(Path(file).read_text()):
        folder = P / 'other-commands' / m['round']
        if m['round'] not in attempts:
            attempts[m['round']] = {r['attempt']: r for r in map(json.loads, (folder / 'attempts/attempts.jsonl').read_text().splitlines())}
        row = attempts[m['round']].get(m['name'])
        if row is None or row['command'] != 'grasp':
            left['no such grasp'] += 1
            continue
        data = next(d for d in (folder / 'data', P / 'data') if (d / 'trajectories' / row['trajectory']).exists())
        t = l.opened(data / 'trajectories' / row['trajectory'])
        with np.load(folder / 'attempts/decisions' / f"{m['name']}.npz") as z, np.load(folder / 'attempts/motion' / f"{m['name']}.npz") as motion:
            d = int(np.abs(z['time_s'] - m['tick'] * .002).argmin())
            if abs(z['time_s'][d] - m['tick'] * .002) > .05:
                left['no plan at that tick'] += 1
                continue
            i = int(np.abs(motion['time_s'] - z['time_s'][d]).argmin())
            bodies, links = motion['body_poses_xyz_wxyz'][i], motion['arm_poses_xyz_wxyz'][i]
            sample = {k: z[k][d] for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
            sample['roles'], plan, applied = [str(x) for x in z['roles'][d]], z['plan_rad'][d], z['applied_before_rad'][d]
        told, place = row['target'], sample['roles'].index('object')
        pieces, origin, axes = look(t, bodies, links)
        shown = Counter(pieces[pieces >= 0].tolist())
        if not sample['entity_box'][place, 7]:
            left['told piece not in view'] += 1
            continue
        mine, want = np.array(numbers((middle(t, bodies, told) - origin) @ axes, box_of_pixels(pieces == told, 30))), sample['entity_box'][place]
        off.append(np.abs(mine - want)[:7] * [1, 1, 1, 320, 240, 320, 240])
        at = middle(t, bodies, told)
        near = sorted((float(np.linalg.norm((middle(t, bodies, k) - at)[:2])), k) for k, n in shown.items() if k != told and n >= LEAST)
        near = next(((far, k) for far, k in near if .012 <= far <= .06), None)
        other = None
        if near:
            other = sample['entity_box'].copy()
            other[place] = numbers((middle(t, bodies, near[1]) - origin) @ axes, box_of_pixels(pieces == near[1], 30))
        rows.append(dict(m, target=told, pile=row['pile'], pieces=row['pieces'], success=row['success'], sample=sample, plan=plan, applied=applied, limits=np.asarray(t.joint_limits), map=pieces.astype(np.int16), told_pixels=shown[told], told_at=at, other=near and near[1], other_at=None if near is None else middle(t, bodies, near[1]), other_box=other))
    FILE.write_bytes(pickle.dumps(rows))
    print('moments', len(rows), 'left out', dict(left), '| with a neighbour', sum(r['other'] is not None for r in rows), '| my box against the one told, median', np.median(off, 0).round(2), '90%', np.percentile(off, 90, axis=0).round(2))


def run(label, device='mps', most=None):
    import torch
    from torch.utils.data import default_collate
    from so101 import train_entity_sim as trainer
    from so101.control_model.mask_head import attach_mask_head
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    import quick
    name, where = label.split('=')
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(10e9 / torch.mps.recommended_max_memory())
    loaded = l.model_of(where, device)
    policy, config, folder = loaded[0], loaded[1], l.ROOT / 'outputs' / where
    statistics = json.loads((folder / 'metadata.json').read_text())['normalization']
    rows, hands = pickle.loads(FILE.read_bytes())[:most and int(most)], quick.Quick().robot
    pattern = next(x['sample'] for x in torch.load(W / 'fresh-early7.pt', weights_only=False))
    asks = [(r, r['sample']) for r in rows] + [(r, dict(r['sample'], entity_box=r['other_box'])) for r in rows if r['other'] is not None]
    seeds = np.array([[int.from_bytes(f"{r['name']}/{r['tick']}/{d}".encode()[-7:], 'big') % 2 ** 31 for d in range(DRAWS)] for r, _ in asks])  # The same noise for both questions.
    aims, chunks = [], []
    for low in range(0, len(asks), 8):
        some = asks[low:low + 8]
        made = l.ways(loaded, [dict(sample={k: v for k, v in s.items()}) for _, s in some], seeds[low:low + 8], device)
        for k, (r, _) in enumerate(some):
            last = encode_joints(r['applied'], r['limits']).astype(np.float32)
            ways = [decode_joints(decode_actions(x, last, statistics), r['limits']) for x in made[:, k]]
            ends = []
            for q in ways:
                shut = np.flatnonzero(q[:, 5] < r['applied'][5] - .1)
                ends.append(hands.hand(q[shut[0] if len(shut) else -1])[:3])
            aims.append(np.array(ends))
            chunks.append(made[0, k])
    head = attach_mask_head(policy, torch.load(folder / 'mask_head.pt', map_location='cpu'))
    policy.eval()
    marked, both = [], hasattr(head, 'goal_question')
    for low in range(0, len(asks), 8):
        some, total = asks[low:low + 8], 0
        filled = len(some) + len(some) % 2
        batch = default_collate([dict(pattern, **{k: torch.as_tensor(np.asarray(s[k])).to(pattern[k].dtype) for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}, actions=torch.as_tensor(chunks[min(low + i, len(asks) - 1)], dtype=torch.float32), roles=s['roles'], task=TASK_PROMPTS['grasp']) for i, (_, s) in enumerate((some + some[-1:])[:filled])])
        batch['images'] = batch['images'].float().div_(255)
        for draw in range(DRAWS):
            kept = []
            hook = head.register_forward_hook(lambda m, a, o: kept.append(o.float().cpu()))
            torch.manual_seed(1000 + draw)  # The same noise and times for both questions only on average.
            with torch.no_grad():
                trainer.supervised_batch_losses(policy, batch, config, device, 'blind', False, 1., 1., 1., .1, micro_batch_size=8)
            hook.remove()
            assert len(kept) == 1 + both, len(kept)
            total = total + kept[0].sigmoid()[:len(some)] / DRAWS
        marked += list((total > .5).numpy())
    OUT.mkdir(exist_ok=True)
    n, second = len(rows), iter(range(len(rows), len(asks)))
    rows_at = np.minimum((np.arange(96) * 2.5 + 1).astype(int), 239), np.minimum((np.arange(128) * 2.5 + 1).astype(int), 319)

    def on(mask, r):
        small, count = r['map'][rows_at[0]][:, rows_at[1]], int(mask.sum())
        here = Counter(small[mask & (small >= 0)].tolist())
        best = here.most_common(1)[0][0] if here else None
        return dict(marked=count, best=best, told_share=round(here[r['target']] / max(sum(here.values()), 1), 3), told_covered=round(here[r['target']] / max(int((small == r['target']).sum()), 1), 3), verdict='nothing' if count < MARKED or best is None else 'told' if best == r['target'] else 'neighbour told' if best == r['other'] else 'other')
    with open(OUT / f'{name}.jsonl', 'w') as f:
        for i, r in enumerate(rows):
            line = {k: r.get(k) for k in ('round', 'name', 'tick', 'aim', 'nearest_piece', 'pile', 'pieces', 'target', 'other', 'told_pixels', 'success')} | dict(mask=on(marked[i], r), aim_off_mm=round(float(np.linalg.norm(aims[i].mean(0)[:2] - r['told_at'][:2])) * 1000, 1))
            if r['other'] is not None:
                j, way = next(second), (r['other_at'] - r['told_at'])[:2]
                line.update(apart_mm=round(float(np.linalg.norm(way)) * 1000, 1), gain=round(float(np.dot(aims[j].mean(0)[:2] - aims[i].mean(0)[:2], way) / np.dot(way, way)), 3), mask_then=on(marked[j], r))
            f.write(json.dumps(line) + '\n')
    report(name)


def report(*names):
    for name in names:
        rows = [json.loads(x) for x in (OUT / f'{name}.jsonl').read_text().splitlines()]
        print('==', name, len(rows))
        for aim in ('right', 'wrong'):
            for size, own in (('40-79', [r for r in rows if 40 <= r['pieces'] < 80]), ('80+', [r for r in rows if r['pieces'] >= 80]), ('all', rows)):
                own = [r for r in own if r['aim'] == aim]
                moved = [r for r in own if 'gain' in r]
                if own:
                    print(f"  {aim:5} {size:5} n {len(own):3} | mask on {dict(Counter(r['mask']['verdict'] if r['mask']['verdict'] != 'neighbour told' else 'other' for r in own))}, of the others the piece closed at {sum(r['mask']['best'] == r['nearest_piece'] and r['mask']['verdict'] not in ('told', 'nothing') for r in own)}, told piece covered {np.median([r['mask']['told_covered'] for r in own]):.2f} | aim off {np.median([r['aim_off_mm'] for r in own]):.0f} mm" + (f" || told the neighbour ({len(moved)}, {np.median([r['apart_mm'] for r in moved]):.0f} mm away): hand goes along {np.median([r['gain'] for r in moved]):.2f} (quarters {np.percentile([r['gain'] for r in moved], 25):.2f} to {np.percentile([r['gain'] for r in moved], 75):.2f}), mask then on it {sum(r['mask_then']['verdict'] == 'neighbour told' for r in moved)}, stays {sum(r['mask_then']['verdict'] == 'told' for r in moved)}" if moved else ''))


if __name__ == '__main__':
    dict(gather=gather, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
