"""Run saved weights on a scene that is still unfolding, with inputs built by the training dataset's own code."""
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model.dense_wrist_provider import DenseProvider
from so101.control_model.live_amodal import LiveAmodal
from so101.control_model.seen_command import JAW, SIZE, Belief, Errors
from so101.control_model.seen_scene import SeenCommand, believe, wrist_rig
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.sft_view import HORIZON
from so101.trajectory_data import command_roles, decode_actions, decode_joints, encode_joints


class LiveScene:
    """The part of a recording that rendering needs, growing as observations arrive."""

    def __init__(self, trajectory):
        self.command, self.parts, self.static_boxes, self.target_part = trajectory.command, trajectory.parts, trajectory.static_boxes, trajectory.target_part
        self.doc = dict(pile_sha256=trajectory.doc['pile_sha256'])
        self.channels = dict(body_poses_xyz_wxyz=np.zeros((0, len(self.parts), 7)), arm_poses_xyz_wxyz=None)

    def __getitem__(self, name):
        return self.channels[name]

    def add(self, bodies, links):
        old = self.channels
        self.channels = dict(body_poses_xyz_wxyz=np.concatenate([old['body_poses_xyz_wxyz'], bodies]),
                             arm_poses_xyz_wxyz=links if old['arm_poses_xyz_wxyz'] is None else np.concatenate([old['arm_poses_xyz_wxyz'], links]))


class LiveProvider(DenseProvider):
    """The training renderer, pointed at a ``LiveScene`` instead of a file."""

    belief = attempt = None  # For a seen command: what the robot knows by now, and what the errors of this attempt follow from.
    noise_frame = None  # Set it where the scene holds only the newest state, so that the renderer's noise still changes.

    def __init__(self, live, renderer=None):
        super().__init__(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=renderer)
        self.live = live

    def prepare(self, source, episode, rows, index, end):
        self.images, self.current = [], source
        self.guard()
        if self.scene is None:
            self.scene = self.scene_type(self.live, **self.renderer)
            self.amodal = LiveAmodal(self.scene)
        self.scene._bodies, self.scene._links = self.live['body_poses_xyz_wxyz'], self.live['arm_poses_xyz_wxyz']
        if self.noise_frame is not None:
            profile = self.scene.renderer.profile
            self.scene._profile = dict(profile, seed=profile['seed'] + self.noise_frame - rows[index]['source_frame'])
        # The rows after the newest observation repeat it, so its labels are theirs. The GPU traces meanwhile.
        self.start(rows[index])
        self._prepare_labels(source, episode, rows, index, index, False, False, 0.)
        if self.seen is not None:
            frame, roles = rows[index]['source_frame'], len(rows[index]['command_roles'])
            told = SeenCommand(self.scene, self.amodal.middle, self.belief.closed).now(frame, self.belief, self.attempt, self.seen, self.noise_frame)
            rows[index].update(seen_now=told, seen_future=np.zeros((HORIZON, roles, SIZE)), seen_known=np.zeros((HORIZON, roles)))  # A live window has nothing to predict.
        found = {key: value for key, value in rows[index].items() if key.startswith(('amodal_', 'command_'))}
        for row in rows[index + 1:end + 1]:
            if row['source_frame'] != rows[index]['source_frame']:
                raise ValueError('a live window has no future')
            row.update(found)


class LivePolicy:
    """Feed it observations as they are measured; ``targets`` gives the next joint targets in radians."""

    def __init__(self, loaded, trajectory, device='mps', seed=0, renderer=None, provider=None, errors=Errors()):
        """``errors``: how far what the policy is told is from the truth, for one that gets a seen command."""
        self.policy, self.config, self.normalization = loaded
        self.limits, self.device, self.seed, self.calls = trajectory.joint_limits, device, seed, 0
        self.live = LiveScene(trajectory)
        command = trajectory.command
        self.rows, self.roles = [], command_roles(command['phrase'])
        name = trajectory.doc['recording_id']
        episode = dict(task=command['phrase'], target=command['target_index'], recording_id=name, recording_sha256=trajectory.doc['recording_sha256'],
                       original_grade={}, dense_recording=str(trajectory.folder))
        # Only what building one sample reads; the dataset itself opens files this scene doesn't have.
        self.dataset = object.__new__(EntityTrajectoryDataset)
        for key in ('state_mean', 'state_std', 'action_mean', 'action_std'):
            setattr(self.dataset, key, np.asarray(self.normalization[key], np.float32))
        offsets = self.normalization.get('offset_std')
        self.dataset.__dict__.update(
            offset_std=None if offsets is None else np.asarray(offsets, np.float32), dense_live=True, current_rgb_only=True, phase_prompts=False, storage=None,
            box_sights=self.config.box_sights, horizon=HORIZON, history_steps=self.config.history_steps, max_entities=self.config.max_entities,
            wrist_rgb_provider=provider or LiveProvider(self.live, renderer), episodes=[(name, episode, None)], samples=[(0, 0)])
        self.belief = None
        if getattr(self.config, 'seen_command', False):
            self.belief, self.target = Belief(float(self.limits[JAW, 0]), errors), command['target_index']
            self.dataset.seen_command = errors
            self.dataset.wrist_rgb_provider.__dict__.update(seen=errors, belief=self.belief, attempt=str(seed))

    def observe(self, joints, arm_poses, body_poses, previous_applied, time_s=None):
        self.live.add(np.asarray(body_poses), np.asarray(arm_poses))
        if self.belief is not None:
            rig, jaw, told = wrist_rig(), np.asarray(joints)[:, JAW], np.asarray(previous_applied)[:, JAW]
            believe(self.belief, np.asarray(body_poses)[:, self.target], np.asarray(arm_poses)[:, rig['link']], rig, jaw, np.where(np.isfinite(told), told, jaw))
        states = encode_joints(joints, self.limits)
        for i, state in enumerate(states):
            known = np.isfinite(previous_applied[i]).all()
            applied = encode_joints(previous_applied[i], self.limits).tolist() if known else None
            frame = len(self.rows)
            self.rows.append(dict(source_frame=frame, tick=frame, elapsed=0., phase='', command_roles=list(self.roles), state=state.tolist(),
                                  action=state.tolist(), prior_valid=known, previous_applied=applied))

    def sample(self):
        """The newest observation as the training dataset would present it. Future rows only fill labels, which nothing here reads."""
        steps = self.config.history_steps
        history = [dict(row) for row in self.rows[-steps:]]
        if len(history) < steps or any(row['previous_applied'] is None for row in history):
            raise ValueError(f'the policy needs {steps} observations with a target before each')
        rows = history + [dict(history[-1]) for _ in range(HORIZON)]
        name, episode, _ = self.dataset.episodes[0]
        self.dataset.episodes, self.dataset.samples = [(name, episode, rows)], [(0, steps - 1)]
        np.random.seed((self.seed + self.calls) & 0x7fffffff)
        return self.dataset[0]

    def targets(self):
        from so101.train_entity_sim import supervised_batch_losses  # Import cycle.

        batch, seed = default_collate([self.sample()]), (self.seed * 1000003 + self.calls) & 0x7fffffff
        self.calls += 1
        with torch.no_grad():
            chosen = supervised_batch_losses(self.policy, batch, self.config, self.device, 'blind', False, 1., 1., 1., .1, micro_batch_size=2,
                                             window_seeds=[seed], sample_actions=True).float().cpu().numpy()[0]
        last = np.asarray(self.rows[-1]['previous_applied'], np.float32)
        return decode_joints(decode_actions(chosen, last, self.normalization), self.limits)

