"""What one picture of the wrist camera costs, alone: the first of a pile (loading) and each further one, by samples; and what the box and mask cost. usage: split_picture.py PKL      GPU for itself, ~1 min"""
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import byheart as b


def main():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import SeenCommand, believe, wrist_rig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    weights = b.ROOT / 'outputs/night-3/weights-3280-mean'
    config, norm, rig = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization'], wrist_rig()
    folder = b.P / 'other-commands' / Path(sys.argv[1]).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
    rows, spent, old = pickle.loads(Path(sys.argv[1]).read_bytes())[:60:12], [0., 0], SeenCommand.pixels

    def pixels(self, *args):
        began = time.perf_counter()
        try:
            return old(self, *args)
        finally:
            spent[0] += time.perf_counter() - began
            spent[1] += 1
    SeenCommand.pixels = pixels
    for samples in (256, 128, 64):
        first, later, masks = [], [], []
        for r in rows:
            t = load_trajectory(folder / r['id'])
            bodies, joints, own = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['joint_positions_rad']), t.command['target_index']
            links, limits = np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(bodies), -1, 7), np.asarray(t.joint_limits)
            began = time.perf_counter()
            world = World(folder / r['id'], config, norm, {'samples': samples}, Errors())
            for k, f in enumerate(np.linspace(3, len(bodies) - 1, 9).astype(int)):
                belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:f + 1, own], links[:f + 1, rig['link']], rig, joints[:f + 1, JAW], joints[:f + 1, JAW])
                spent[:] = [0., 0]
                began = began if k == 0 else time.perf_counter()
                world.look(int(f), 0, joints[f - 3:f + 1], joints[f - 3:f + 1], links[:f + 1], bodies[:f + 1], belief, 'x')
                (later if k else first).append(time.perf_counter() - began)
                if k:
                    masks.append(spent[0])
        print(f'{samples} samples: first picture of a pile {np.median(first):.2f} s (pieces {len(t.parts)} in the last), each further one {1e3 * np.median(later):.0f} ms (90%: {1e3 * np.percentile(later, 90):.0f}), of it the piece\'s pixels {1e3 * np.median(masks):.0f} ms', flush=True)
    print('PICTURE OVER')


if __name__ == '__main__':
    main()
