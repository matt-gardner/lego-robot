"""Every training pile through one renderer: switch, pose, RGB and label times, memory, and retraces.

usage: catalog_test.py DATA
"""
import ctypes
import os
from pathlib import Path
import sys
import time

import numpy as np

from so101.control_model.dense_render_memory import _Usage
from so101.sft_view import SftView, current
from so101.wrist_renderer import wrist_renderer

usage = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage


def footprint():
    info = _Usage()
    usage(os.getpid(), 0, ctypes.byref(info))
    return info.footprint / 2**30


data = Path(sys.argv[1])
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
r = wrist_renderer()
print('memory after start', round(footprint(), 2), 'GiB')
rows = {}
for x in view.report['recordings'].values():
    rows.setdefault(x['pile_sha256'], x)
for turn in range(2):
    times, failures, triangles = [], [], []
    for pile, x in rows.items():
        t = view.trajectory(x['trajectory'])
        bodies, links = t['body_poses_xyz_wxyz'], t['arm_poses_xyz_wxyz']
        parts, walls = t.parts, t.static_boxes
        c = t.command
        disk = None if c['phrase'] not in ('push', 'place') else (*c['goal_xy'], -.003, .01)
        n = r.trace_graph.n_recordings
        s = [time.monotonic()]
        try:
            r.set_pile(pile, parts, walls)
        except Exception as error:
            failures.append((x['trajectory'], repr(error)))
            continue
        s.append(time.monotonic())
        r.pose(bodies[10], links[10])
        s.append(time.monotonic())
        r.rgb(1)
        s.append(time.monotonic())
        at = np.arange(10, min(61, len(bodies)))
        r.visible(bodies[at], links[at], c['target_index'], disk)
        s.append(time.monotonic())
        times.append([*np.diff(s), r.trace_graph.n_recordings - n])
        triangles.append(sum(len(r.library.part(p['part_id'], p['frame'])[0]) for p in parts))
    a = np.array(times)
    print('pass', turn, 'piles', len(a), 'distinct parts decoded', len(r.library.cache), 'colours', len(r.library.palette.index), 'failures', failures)
    print('  median/p90/max seconds: ' + ', '.join(f'{k} {np.median(v):.3f}/{np.percentile(v, 90):.3f}/{v.max():.3f}' for k, v in zip(('switch', 'pose', 'rgb', 'labels'), a.T)),
          'retraces', int(a[:, 4].sum()), 'triangles max', max(triangles), 'memory', round(footprint(), 2), 'GiB', flush=True)
