"""What a render worker shows and tells the model for some moments of recordings: run with two checkouts on PYTHONPATH and compare. GPU, one small renderer.
usage: look_same.py write FILE.npz | look_same.py compare A.npz B.npz"""
import json
import os
from pathlib import Path
import sys

import numpy as np


def write(file):
    from so101.control_model.seen_command import Errors
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    import so101

    root = Path(os.environ['LEGO_ROOT'])
    weights = root / 'outputs/grpo-1/weights-5'
    config = EntityModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads((weights / 'entity_config.json').read_text()).items()})
    normalization = json.loads((weights / 'metadata.json').read_text())['normalization']
    data = Path(os.environ['LEGO_PLANNER']) / 'other-commands/rl-starts-1/data/trajectories'
    rows, found = json.loads((Path(__file__).parent / 'rl-starts-grpo2.json').read_text()), {}
    for i in (0, 3, 6, 11, 17):
        trajectory = load_trajectory(data / rows[i]['trajectory'])
        world, ticks = World(trajectory.folder, config, normalization, dict(keep_piles=6), Errors(), True), trajectory.observation_ticks
        from so101.control_model.seen_command import Belief, JAW
        from so101.control_model.seen_scene import believe, wrist_rig
        for k in (20, 70, 130):
            frames = np.arange(k - 7, k + 1)
            joints, applied = trajectory['joint_positions_rad'][frames], trajectory['requested_joint_targets_rad'][ticks[frames]]
            arm, body = trajectory['arm_poses_xyz_wxyz'][frames], trajectory['body_poses_xyz_wxyz'][frames]
            belief, rig = Belief(float(trajectory.joint_limits[JAW, 0]), Errors()), wrist_rig()
            believe(belief, body[:, trajectory.command['target_index']], arm[:, rig['link']], rig, joints[:, JAW], applied[:, JAW])
            shown = world.look(k, 7 + k, joints, applied, arm, body, belief=belief, attempt=f'{k}:{i}')
            found.update({f'{i}/{k}/{key}': np.asarray(value) for key, value in shown.items()})
    np.savez(file, **{key: value.astype(str) if value.dtype == object else value for key, value in found.items()})
    print('from', so101.__path__, len(found), 'arrays')


def compare(a, b):
    a, b = np.load(a), np.load(b)
    assert set(a.files) == set(b.files)
    other = [key for key in a.files if a[key].tobytes() != b[key].tobytes()]
    print(len(a.files), 'arrays,', len(other), 'differ', {key: float(np.abs(a[key].astype(float) - b[key]).max()) for key in other if a[key].dtype.kind != 'U'})


if __name__ == '__main__':
    write(sys.argv[2]) if sys.argv[1] == 'write' else compare(*sys.argv[2:])
