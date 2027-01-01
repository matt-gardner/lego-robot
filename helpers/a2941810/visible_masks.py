"""The told piece's TRUE VISIBLE pixels in each state of the reader check, 320 x 240, by the renderer that made the pictures: what separates the model's mask from the true outline, its errors, its coarseness, or what is hidden?
usage: visible_masks.py SHARD OF PKL...      -> probe-where/visible-SHARD.npz (order of the files given)"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import byheart as b
from probe_where import OUT


def main():
    from so101.control_model import seen_scene
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    shard, of = int(sys.argv[1]), int(sys.argv[2])
    weights = b.ROOT / 'outputs/night-3/weights-3280-mean'
    config, norm, rig = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization'], wrist_rig()
    kept, old = [], seen_scene.SeenCommand.pixels

    def pixels(self, body, frame):
        found = old(self, body, frame)
        if body == self.scene.target_index:
            kept.append(np.asarray(found))
        return found
    seen_scene.SeenCommand.pixels = pixels
    jobs, began = [], time.time()
    for file in sys.argv[3:]:
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
        jobs += [(folder / r['id'], r['frame'], r['sample']['entity_box']) for r in pickle.loads(Path(file).read_bytes())]
    out, boxes = {}, 0.
    for i in range(shard, len(jobs), of):
        folder, frame, box = jobs[i]
        t = load_trajectory(folder)
        bodies, joints, applied, own = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['joint_positions_rad']), np.asarray(t['applied_joint_targets_rad']), t.command['target_index']
        links, ticks, limits = np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(bodies), -1, 7), np.asarray(t.observation_ticks), np.asarray(t.joint_limits)
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:frame + 1, own], links[:frame + 1, rig['link']], rig, joints[:frame + 1, JAW], told[:frame + 1, JAW])
        kept.clear()
        again = World(folder, config, norm, {'samples': 1}, Errors()).look(frame, 0, joints[frame - 3:frame + 1], told[frame - 3:frame + 1], links[:frame + 1], bodies[:frame + 1], belief, f'0:{folder.name}')
        boxes = max(boxes, float(np.abs(np.asarray(again['entity_box'], float) - np.asarray(box, float)).max()))
        out[i] = kept[0] if kept else np.zeros((240, 320), bool)
        if len(out) % 100 == 0:
            print(len(out), 'of', len(range(shard, len(jobs), of)), round((time.time() - began) / len(out), 2), 's each', 'boxes apart at most', round(boxes, 4), flush=True)
    keys = np.array(sorted(out))
    np.savez_compressed(OUT / f'visible-{shard}.npz', index=keys, masks=np.packbits(np.array([out[k] > 0 for k in keys]), axis=-1), of=len(jobs))
    print('VISIBLE OVER', len(keys), 'boxes apart at most', boxes, 'empty', sum(not (out[k] > 0).any() for k in keys), flush=True)


if __name__ == '__main__':
    main()
