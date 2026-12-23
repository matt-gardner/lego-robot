"""A miniature published data tree written through the production writers."""
import hashlib
import json

import numpy as np
import pytest

from so101.pile_catalog import digest, publish_catalog
from so101.sft_view import add_new, publish
from so101.trajectory_data import save_trajectory

LIMITS = [[-2., 2.]] * 5 + [[-.174533, 1.7453292]]


class LegoData:
    def __init__(self, root):
        self.root = root
        self.robot = json.dumps({'joints': [{'range': r} for r in LIMITS]}).encode()
        self.robot_sha256 = digest(self.robot)
        (root / 'robot').mkdir()
        (root / f'robot/robot-{self.robot_sha256}.json').write_bytes(self.robot)
        part = json.dumps({'part_id': '3001', 'frame': {'metres_per_ldu': .0004}}).encode()
        self.catalog_id, _ = publish_catalog(root / 'catalog/rust-pile-catalogs', {'3001': digest(part)}, lambda _: part)

    def pile(self, name, parts=2):
        folder = self.root / 'piles' / name
        folder.mkdir(parents=True)
        body = json.dumps(dict(name=name, catalog_id=self.catalog_id, plan=[{'part_id': '3001'}] * parts,
                               final_poses_xyzwxyz=[[i * .1, 0., 0., 1., 0., 0., 0.] for i in range(parts)])).encode()
        (folder / 'pile.json').write_bytes(body)
        return digest(body)

    def recording(self, name, frames=80, *, phrase='grasp', pile='pile_0001', parts=2, scale=.003, **changes):
        """Moving arm at ten control ticks per observation; applied controls lag the request."""
        path = self.root / 'piles' / pile / 'pile.json'
        pile_sha256 = digest(path.read_bytes()) if path.exists() else self.pile(pile, parts)
        controls = (frames - 1) * 10
        tick_q = np.ones((controls + 1, 6)) * np.arange(controls + 1)[:, None] * scale / 10
        tick_q[:, 0] += int(hashlib.sha256(name.encode()).hexdigest()[:4], 16) * 1e-5
        poses = np.zeros((frames, parts, 7))
        poses[..., 3] = 1.
        channels = dict(time_s=np.arange(frames) * .02, phase=np.full(frames, 'move'), joint_positions_rad=tick_q[::10], tick_joint_positions_rad=tick_q,
                        arm_poses_xyz_wxyz=poses[:, :1], body_poses_xyz_wxyz=poses, requested_joint_targets_rad=tick_q[:-1] + .01,
                        applied_joint_targets_rad=tick_q[:-1] + .005, tick_phase=np.full(controls, 'move'))
        for channel in changes.pop('drop', ()):
            del channels[channel]
        doc = dict(trajectory_id='traj_' + name, recording_id=name, recording_sha256=digest(name.encode()), source='test', pile_id=pile,
                   pile_sha256=pile_sha256, robot_sha256=self.robot_sha256, seed=1, target_boxes=None, static_boxes=[], control_dt_s=.002,
                   command=dict(phrase=phrase, target_index=1, goal_xy=[.2, 0.] if phrase in ('push', 'place') else None),
                   success=True, sft_exclusion=None, prefix_ticks=None, prefix_sha256=None)
        return save_trajectory(self.root / 'trajectories', {**doc, **changes}, channels)

    def view(self, held=()):
        report = dict(segments={}, train_segments=[], validation_segments=[], recordings={}, reserved_entries=[], prefix_audit=[],
                      normalization={f'{kind}_{stat}': [float(stat == 'std')] * 6 for kind in ('state', 'action') for stat in ('mean', 'std')},
                      unavailable_validation_only={}, replaces=dict(revisions=['0' * 64], identity={}, validation_sources=[]))
        skipped = add_new(report, self.root / 'trajectories')
        for key in list(report['train_segments']):
            if key.split('/')[1].removeprefix('traj_') in held:
                report['train_segments'].remove(key)
                report['validation_segments'].append(key)
        (self.root / 'sft').mkdir(exist_ok=True)
        return publish(self.root / 'sft', report), skipped


@pytest.fixture
def lego_data(tmp_path, monkeypatch):
    # These recordings only move an arm; whether a command was carried out is tested in test_outcome_check.py.
    monkeypatch.setattr('so101.outcome_check.problem', lambda _: '')
    root = tmp_path / 'data'
    root.mkdir()
    return LegoData(root)
