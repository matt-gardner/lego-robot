"""Where the part of a picture goes that does not depend on the samples: placing the pieces (their mesh has room for 225,000 triangles), tracing, conversion; by the room of the mesh. Same picture? GPU for itself, ~1 min. usage: split_render.py PKL"""
from pathlib import Path
import pickle
import sys
import time

import drjit as dr
import numpy as np

import byheart as b


def main():
    from so101.trajectory_data import load_trajectory
    from so101.wrist_renderer import WristRenderer
    folder = b.P / 'other-commands' / Path(sys.argv[1]).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
    recordings = [load_trajectory(folder / r['id']) for r in pickle.loads(Path(sys.argv[1]).read_bytes())[:60:12]]
    kept = {}
    for room in (225_000, 120_000, 60_000):
        w, spent = WristRenderer(capacity=room), {k: [] for k in ('pose', 'trace', 'image', 'visible')}
        for j, t in enumerate(recordings):
            w.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
            bodies, links = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(t['body_poses_xyz_wxyz']), -1, 7)
            for k, f in enumerate(np.linspace(0, len(bodies) - 1, 8).astype(int)):
                dr.sync_thread()
                marks = [time.perf_counter()]
                w.pose(bodies[f], links[f])
                dr.eval(), dr.sync_thread()
                marks.append(time.perf_counter())
                pixels = w.trace(k)
                dr.sync_thread()
                marks.append(time.perf_counter())
                picture = w.image(pixels)
                marks.append(time.perf_counter())
                w.visible(bodies[[f]], links[[f]], t.command['target_index'])
                marks.append(time.perf_counter())
                if k:
                    for name, took in zip(spent, np.diff(marks)):
                        spent[name].append(1e3 * took)
                kept.setdefault((j, k), []).append(picture)
        print(f'room for {w.capacity} triangles:', {name: round(float(np.median(v)), 1) for name, v in spent.items()}, 'ms', flush=True)
    counts = [sum(len(w.library.part(p['part_id'], p['frame'])[0]) for p in t.parts) for t in recordings]
    print('triangles of these piles', counts, '| pictures by room: pixels different', [sum(int((own[0] != other).sum()) for own in kept.values() for other in own[i:i + 1]) for i in (1, 2)], 'highest difference', max(int(np.abs(own[0].astype(int) - o).max()) for own in kept.values() for o in own))
    print('RENDER OVER')


if __name__ == '__main__':
    main()
