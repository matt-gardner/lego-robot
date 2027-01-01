"""The panel of steady turns for a model with a seen command: the same starts, pictures and noise as panels/steady.pkl, told what a real robot could know, without errors. Renders masks on the GPU, small. usage: steady_seen.py CODE OUT.pkl"""
import json
import os
from pathlib import Path
import pickle
import sys

sys.path[:0] = [sys.argv[1] + '/src']
import numpy as np
import torch

from so101.control_model.dense_wrist_provider import DenseProvider
from so101.control_model.live_amodal import LiveAmodal
from so101.control_model.seen_command import Errors
from so101.control_model.seen_scene import SeenCommand, jaws_of
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory

scaling = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-2-same-model/training/metadata.json').read_text())['normalization']

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
F = W / 'validation/r2-old'
panel, done, provider = pickle.loads((W / 'panels/steady.pkl').read_bytes()), {}, DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
boxes = 0
for r in map(json.loads, open(F / 'attempts.jsonl')):  # The same choice as steady_panel.py.
    if r['start'] in done or not r['late']:
        continue
    t, z = load_trajectory(ROOT / 'data/trajectories' / r['trajectory']), np.load(F / 'decisions' / f"{r['attempt']}.npz")
    told, tick = np.asarray(t['requested_joint_targets_rad']), r['outcome']['late_start']['tick']
    teacher = told[np.minimum(tick + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)]
    if np.degrees(np.abs(teacher[:, 4] - z['applied_before_rad'][0, 4])).max() >= 10:
        continue
    sample = dict(panel.samples[len(done)])
    assert np.array_equal(sample['images'].numpy(), z['images'][0]) and np.allclose(sample['entity_box'].numpy(), z['entity_box'][0])
    scene = provider.scene_type(t, samples=256)
    frame = int(np.abs(t.observation_ticks - tick).argmin())
    if any(r['late'].get('joint_offset') or ()):  # The start stands beside the path; so does the camera. The arm as it was measured there.
        links = np.array(t['arm_poses_xyz_wxyz'])
        links[frame] = robot_of(t).arm_fk(decode_joints(z['history_state'][0][-1] * np.array(scaling['state_std']) + np.array(scaling['state_mean']), t.joint_limits))
        scene._links = links
    command = SeenCommand(scene, LiveAmodal(scene).middle, float(t.joint_limits[5, 0]))
    now = np.asarray(command.now(frame, command.belief(frame, jaws_of(t), Errors()), t.doc['recording_sha256']), np.float32)
    roles = [str(x) for x in z['roles'][0]][:int(z['entity_mask'][0].sum())]
    assert len(roles) == 1 == len(now), (roles, now.shape)
    old = np.asarray(sample['entity_box'][0])
    # The old sight's direction and the new one must agree: the same piece in the same picture.
    far = np.degrees(np.arccos(np.clip(now[0, :3] @ (old[[0, 1, 5]] / np.linalg.norm(old[[0, 1, 5]])), -1, 1)))
    print(len(done), r['start'], 'frame', frame, 'tick off by', int(t.observation_ticks[frame] - tick), 'direction off by', round(float(far), 2), 'box', now[0, 3:].round(3).tolist(), flush=True)
    assert far < .5, 'the direction does not fit the picture'
    box = torch.zeros((sample['entity_box'].shape[0], now.shape[1]))
    box[0] = torch.from_numpy(now[0])
    sample.update(entity_box=box, entity_visibility=torch.zeros_like(sample['entity_visibility']), future_box=torch.zeros((50, box.shape[0], now.shape[1])), future_box_known=torch.zeros((50, box.shape[0])))
    boxes += now[0, 7] > 0
    done[r['start']] = sample
assert len(done) == len(panel.samples)
panel.samples = list(done.values())
Path(sys.argv[2]).write_bytes(pickle.dumps(panel))
print(len(done), 'states,', int(boxes), 'with a box')
