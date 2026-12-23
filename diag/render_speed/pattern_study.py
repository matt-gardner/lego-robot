"""Default choice check: error on every window, repeated patterns, and a picture sheet. usage: DATA BASE.pkl SHEET.png"""
from pathlib import Path
import pickle
import sys

import cv2
import mitsuba as mi
import numpy as np

from so101.sft_view import SftView, current
from so101.wrist_renderer import WristRenderer

data, base, sheet = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
cases = pickle.loads(base.read_bytes())[1::2]
SEEDS = 8


def srgb(x):
    x = np.clip(x * 1.5, 0, 1)
    return 255 * np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def show(r, case):
    t = view.trajectory(view.report['segments'][case['key'][0]]['trajectory'])
    f = case['labels'][0]['source_frame']
    r.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
    r.pose(t['body_poses_xyz_wxyz'][f], t['arm_poses_xyz_wxyz'][f])
    return t, f


def lag(e, dy, dx):
    a, b = e[:240 - dy or None, :320 - dx or None], e[dy:, dx:]
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


refs, shots, boxes = {}, {}, {}
for name, spp in (('independent', 1024), ('multijitter', 512), ('multijitter', 256), ('multijitter', 128)):
    r = WristRenderer(sampler=name, samples=spp)
    for i, case in enumerate(cases):
        t, f = show(r, case)
        shoot = lambda seed: np.array(r.trace_graph(r.scene, mi.UInt32(seed)))
        if i not in refs:
            refs[i] = srgb(np.mean([shoot(5000 + k) for k in range(32)], 0))
            m, _ = r.visible(t['body_poses_xyz_wxyz'][[f]], t['arm_poses_xyz_wxyz'][[f]], t.command['target_index'])
            boxes[i] = m[0][0]
        images = np.stack([srgb(shoot(1108 + f + k)) for k in range(SEEDS)])  # Consecutive seeds, as consecutive frames use.
        shots[name, spp, i] = images[0]
        e = images - refs[i]
        rms = np.sqrt((e ** 2).mean(axis=(1, 2, 3)))
        # Residuals of different seeds must be unrelated: a repeated pattern would survive averaging over seeds.
        same = np.mean([(e[a] * e[b]).sum() / np.sqrt((e[a] ** 2).sum() * (e[b] ** 2).sum()) for a in range(SEEDS) for b in range(a)])
        left = np.sqrt((e.mean(0) ** 2).mean())
        near = [np.mean([lag(x, *d) for x in e]) for d in ((0, 1), (1, 0), (0, 2), (0, 4), (0, 8), (8, 8))]
        print(f"{name} {spp} {case['key'][0][:9]} {case['task']:6} rms {rms.mean():.3f} max-seed {rms.max():.3f} seed-to-seed correlation {same:+.4f} "
              f"mean-of-{SEEDS} {left:.3f} (independent noise predicts {rms.mean() / np.sqrt(SEEDS):.3f}) neighbour correlation {np.round(near, 3)}", flush=True)
rows = []
labels = ['reference 32768', 'today 1024', 'multijitter 512', 'multijitter 256', 'multijitter 128']
for i in (8, 0, 1, 5, 3):
    case, ys_xs = cases[i], np.nonzero(boxes[i])
    y, x = (int(np.median(v)) if len(v) else c for v, c in zip(ys_xs, (120, 160)))
    y, x = min(max(y, 30), 210), min(max(x, 40), 280)
    full, crop = [], []
    for label, im in zip(labels, [refs[i]] + [shots[k][...] for k in (('independent', 1024, i), ('multijitter', 512, i), ('multijitter', 256, i), ('multijitter', 128, i))]):
        im = np.clip(np.rint(im), 0, 255).astype(np.uint8)[..., ::-1]
        big = cv2.resize(im, (512, 384), interpolation=cv2.INTER_LINEAR)
        zoom = cv2.resize(im[y - 30:y + 30, x - 40:x + 40], (512, 384), interpolation=cv2.INTER_NEAREST)
        for w, s in ((4, (0, 0, 0)), (1, (255, 255, 255))):
            cv2.putText(big, f"{case['task']}: {label}", (8, 22), 0, .6, s, w, cv2.LINE_AA)
        full.append(big), crop.append(zoom)
    rows += [np.hstack(full), np.hstack(crop)]
sheet.parent.mkdir(parents=True, exist_ok=True)
if sheet.exists():
    raise FileExistsError(sheet)
cv2.imwrite(str(sheet), np.vstack(rows))
