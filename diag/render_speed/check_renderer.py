"""Compare WristRenderer with saved output of the stock renderer (owner_bench.py) on the same windows.

usage: check_renderer.py DATA BASE.pkl [--images FOLDER]
"""
import argparse
import hashlib
from pathlib import Path
import pickle
import time

import numpy as np

from so101.sft_view import SftView, current
from so101.wrist_renderer import wrist_renderer

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('base', type=Path)
parser.add_argument('--images', type=Path)
args = parser.parse_args()
view = SftView(args.data / 'sft/revisions' / current(args.data / 'sft'))
began = time.monotonic()
r = wrist_renderer()
print('process start', round(time.monotonic() - began, 2))
bits = flips = frames = 0
for case in pickle.loads(args.base.read_bytes()):
    key, offset = case['key']
    spec = view.report['segments'][key]
    t = view.trajectory(spec['trajectory'])
    index = [row['source_frame'] for row in case['labels']]
    c = t.command
    disk = None if c['phrase'] not in ('push', 'place') else (*c['goal_xy'], -.003, .008 if c['phrase'] == 'push' else .010)
    marks = [time.monotonic()]
    switched = r.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
    marks.append(time.monotonic())
    r.pose(t['body_poses_xyz_wxyz'][index[0]], t['arm_poses_xyz_wxyz'][index[0]])
    marks.append(time.monotonic())
    n = r.trace_graph.n_recordings
    image = r.rgb(r.profile['seed'] + index[0])
    marks.append(time.monotonic())
    masks, covered = r.visible(t['body_poses_xyz_wxyz'][index], t['arm_poses_xyz_wxyz'][index], c['target_index'], disk)
    marks.append(time.monotonic())
    quick = r.seen(t['body_poses_xyz_wxyz'][index], t['arm_poses_xyz_wxyz'][index], c['target_index'], disk)
    assert np.array_equal(quick, np.stack([m.any(axis=(1, 2)) for m in masks], 1)), 'sparse visibility differs'
    exact = area = 0
    for i, row in enumerate(case['labels']):
        for m, h, px, v in zip(masks, row['visible_mask_sha256'], row['visible_mask_pixels'], row['command_visibility']):
            exact += hashlib.sha256(np.packbits(m[i]).tobytes()).hexdigest() == h
            area += abs(int(m[i].sum()) - px)
            flips += bool(m[i].any()) != bool(v)
            bits += 1
        if covered is not None and int(covered[i].sum()) != row['projected_disk_pixels']:
            print('  disk projection differs', int(covered[i].sum()), row['projected_disk_pixels'])
    e = image.astype(float) - case['rgb']
    s = np.diff(marks)
    print(f"{key[:9]} {c['phrase']:6} pile {s[0]:.3f} ({'new' if switched else 'same'}) pose {s[1]:.3f} rgb {s[2]:.3f} traced {r.trace_graph.n_recordings - n} labels {s[3]:.3f}"
          f" | image rms {np.sqrt((e ** 2).mean()):.2f} mean {e.mean():+.3f} max {abs(e).max():.0f} | masks exact {exact}/{51 * len(masks)} area difference {area} px", flush=True)
    if args.images:
        import cv2
        args.images.mkdir(exist_ok=True)
        cv2.imwrite(str(args.images / f"{key[:9]}_{c['phrase']}_{index[0]}.png"), np.hstack([case['rgb'], image, np.clip(abs(e) * 8, 0, 255).astype(np.uint8)])[..., ::-1])
print('visibility flags', bits, 'changed', flips)
