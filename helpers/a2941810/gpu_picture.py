"""GPU time of a picture, as the driver counts it for this process alone, so it can run beside other work: all of it at 256 samples, without the tracing (1 sample), and the parts apart. usage: gpu_picture.py PKL [COUNT]"""
from pathlib import Path
import os
import pickle
import sys
import time

import drjit as dr
import numpy as np

import byheart as b
from attempts import gpu_seconds


def main():
    from so101.trajectory_data import load_trajectory
    from so101.wrist_renderer import WristRenderer
    folder, count = b.P / 'other-commands' / Path(sys.argv[1]).stem.removeprefix('mine-mine-') / 'before-lift/trajectories', int(sys.argv[2]) if len(sys.argv) > 2 else 120
    recordings = [load_trajectory(folder / r['id']) for r in pickle.loads(Path(sys.argv[1]).read_bytes())[:96:12]]
    scenes = [(t, np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(t['body_poses_xyz_wxyz']), -1, 7)) for t in recordings]
    many, one = WristRenderer(samples=256, keep_piles=8), WristRenderer(samples=1, keep_piles=8)
    seconds = lambda: gpu_seconds().get(os.getpid(), 0.)

    def run(name, w, switch, *parts):
        def picture(i):
            t, bodies, links = scenes[i % len(scenes) if switch else 0]
            f = (7 * i) % len(bodies)
            w.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
            if 'pose' in parts:
                w.pose(bodies[f], links[f])
                dr.eval()
            if 'trace' in parts:
                w.image(w.trace(i))
            if 'visible' in parts:
                w.visible(bodies[[f]], links[[f]], t.command['target_index'])
        for i in range(2 * len(scenes)):
            picture(i)
        dr.sync_thread()
        time.sleep(.5)
        before, own, began = seconds(), time.process_time(), time.time()
        for i in range(count):
            picture(i)
        dr.sync_thread()
        took, own = time.time() - began, time.process_time() - own
        time.sleep(.5)
        print(f'{name:58} GPU {1e3 * (seconds() - before) / count:5.1f} ms, processor {1e3 * own / count:5.1f} ms, wall {1e3 * took / count:5.1f} ms a picture', flush=True)
    for switch in (False, True):
        word = 'another pile each time' if switch else 'one pile'
        run(f'{word}: whole, 256 samples', many, switch, 'pose', 'trace', 'visible')
        run(f'{word}: whole, 1 sample', one, switch, 'pose', 'trace', 'visible')
        run(f'{word}: only placed', one, switch, 'pose')
        run(f'{word}: traced again without placing, 256', many, False, 'trace')
        run(f'{word}: only the piece\'s pixels', one, switch, 'visible')
    print('GPU PICTURE OVER')


if __name__ == '__main__':
    main()
