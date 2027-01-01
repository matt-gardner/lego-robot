"""GPU time of placing one pile (75-133 thousand triangles) in meshes with more or less unused room. Beside the loop. usage: gpu_room.py PKL"""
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
    folder = b.P / 'other-commands' / Path(sys.argv[1]).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
    t = load_trajectory(folder / pickle.loads(Path(sys.argv[1]).read_bytes())[0]['id'])
    bodies, links = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(t['body_poses_xyz_wxyz']), -1, 7)
    seconds, made = lambda: gpu_seconds().get(os.getpid(), 0.), {}
    for room in (80_000, 110_000, 160_000, 225_000):
        w = made[room] = WristRenderer(samples=1, keep_piles=1)
        w.capacity = room
        w._build()
        w.set_pile(t.doc['pile_sha256'], t.parts, t.static_boxes)
    triangles = sum(len(w.library.part(p['part_id'], p['frame'])[0]) for p in t.parts)
    for turn in range(3):
        for room, w in made.items():
            def picture(i):
                w.pose(bodies[7 * i % len(bodies)], links[7 * i % len(bodies)])
                w.image(w.trace(i))
            for i in range(5):
                picture(i)
            time.sleep(.3)
            before, began = seconds(), time.time()
            for i in range(60):
                picture(i)
            took = time.time() - began
            time.sleep(.3)
            print(f'turn {turn}, {triangles} triangles in room for {w.capacity}: GPU {1e3 * (seconds() - before) / 60:.1f} ms, wall {1e3 * took / 60:.0f} ms', flush=True)
    print('ROOM OVER')


if __name__ == '__main__':
    main()
