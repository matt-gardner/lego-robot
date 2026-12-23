"""Error against a 32768-sample reference, and time, for sampler and sample-count choices. usage: DATA BASE.pkl"""
from pathlib import Path
import pickle
import sys
import time

import mitsuba as mi
import numpy as np

from so101.sft_view import SftView, current
from so101.wrist_renderer import WristRenderer

data, base = Path(sys.argv[1]), Path(sys.argv[2])
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
cases = [pickle.loads(base.read_bytes())[i] for i in (1, 3, 5, 7, 11, 15)]


def srgb(x):
    x = np.clip(x * 1.5, 0, 1)
    return 255 * np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def show(r, case):
    t = view.trajectory(view.report['segments'][case['key'][0]]['trajectory'])
    f = case['labels'][0]['source_frame']
    r.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
    r.pose(t['body_poses_xyz_wxyz'][f], t['arm_poses_xyz_wxyz'][f])


refs = {}
for choice in (('independent', 1024), ('multijitter', 1024), ('multijitter', 512), ('multijitter', 400), ('multijitter', 324), ('multijitter', 256), ('multijitter', 196), ('independent', 256)):
    r = WristRenderer(sampler=choice[0], samples=choice[1])
    errors, times, bias = [], [], []
    for i, case in enumerate(cases):
        show(r, case)
        shoot = lambda seed: np.array(r.trace_graph(r.scene, mi.UInt32(seed)))
        if i not in refs:
            refs[i] = srgb(np.mean([shoot(5000 + k) for k in range(32)], 0))
        shoot(1), shoot(2)
        began = time.monotonic()
        images = [srgb(shoot(10 + k)) for k in range(6)]
        times.append((time.monotonic() - began) / 6)
        errors.append(np.mean([np.sqrt(((x - refs[i]) ** 2).mean()) for x in images]))
        bias.append((np.mean(images, 0) - refs[i]).mean())
    print(*choice, 'rms', np.round(errors, 2), 'mean', round(float(np.mean(errors)), 3), 'bias', np.round(bias, 3), 'seconds', np.round(times, 3), 'mean', round(float(np.mean(times)), 3), flush=True)
