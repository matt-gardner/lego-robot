"""The only reader and writer for recorded LEGO trajectories.

``data/trajectories/pile_NNNN/traj_<id>/`` holds ``trajectory.json`` (command,
outcome, provenance) and ``motion.npz`` (numeric channels). Part definitions are
not repeated: they come from the trajectory's pile and the shared catalog.
Consumers use the returned object and never open these files themselves.
"""
from collections.abc import Mapping
from functools import cached_property
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from so101.pile_state import load_pile

SCHEMA = 'lego-trajectory-v2'
SFT_DT = 0.002  # Policy windows assume this native control interval.
PHRASES = ('view', 'grasp', 'place', 'push', 'pickup')
_PILE = re.compile(r'pile_\d{4,}\Z')
_HASH = re.compile(r'[0-9a-f]{64}\Z')
# In a place command: ``goal_xy`` is where the resting piece's bounding-box centre goes. Without this mark it was
# where the origin of the part's catalog frame went, and ``Trajectory.command`` converts it.
BOX_GOAL = {'goal_point': 'resting box centre'}
# Channel name: trailing shape. The first axis is observations, unless the name
# is in TICK_CHANNELS (one row per control tick) or STATE_CHANNELS (ticks + 1).
CHANNELS = {
    'time_s': (), 'phase': (),
    'joint_positions_rad': (6,),
    'arm_poses_xyz_wxyz': (None, 7),
    'body_poses_xyz_wxyz': (None, 7),
}
TICK_CHANNELS = {'requested_joint_targets_rad': (6,), 'tick_phase': (), 'applied_joint_targets_rad': (6,)}
STATE_CHANNELS = {'tick_joint_positions_rad': (6,), 'tick_joint_velocities_rad_s': (6,)}
OPTIONAL = {'applied_joint_targets_rad', *STATE_CHANNELS}


def _shape_ok(array, count, tail):
    return (array.ndim == len(tail) + 1 and len(array) == count
            and all(want is None or have == want for have, want in zip(array.shape[1:], tail)))


def _validate(doc, channels, body_count):
    """Check the shared contract. ``channels`` is any mapping of numeric arrays."""
    command = doc['command']
    if doc.get('schema') != SCHEMA or not _PILE.match(doc.get('pile_id') or ''):
        raise ValueError('not a pile-bound canonical trajectory')
    if doc['robot_sha256'] is not None and not _HASH.match(doc['robot_sha256']):
        raise ValueError('invalid robot model identity')
    if command['phrase'] not in PHRASES or not 0 <= command['target_index'] < body_count:
        raise ValueError('invalid trajectory command')
    goal = command['goal_xy']
    if command['phrase'] in ('place', 'push') and (goal is None or len(goal) != 2 or not np.isfinite(goal).all()):
        raise ValueError('command needs a destination')
    if 'goal_point' in command and (command['phrase'] != 'place' or command['goal_point'] != BOX_GOAL['goal_point']):
        raise ValueError('unknown meaning of the goal')
    known = {**CHANNELS, **TICK_CHANNELS, **STATE_CHANNELS}
    if missing := known.keys() - OPTIONAL - set(channels):
        raise ValueError(f'missing trajectory channels: {sorted(missing)}')
    if unknown := {k for k in channels if k not in known and not k.startswith('recorder_')}:
        raise ValueError(f'unknown trajectory channels: {sorted(unknown)}')
    time, controls = channels['time_s'], len(channels['requested_joint_targets_rad'])
    if not time.size or time[0] != 0 or np.any(np.diff(time) <= 0):
        raise ValueError('invalid observation clock')
    for group, count in ((CHANNELS, len(time)), (TICK_CHANNELS, controls), (STATE_CHANNELS, controls + 1)):
        for name, tail in group.items():
            if name not in channels:
                continue
            array = channels[name]
            if not _shape_ok(array, count, tail):
                raise ValueError(f'invalid {name} shape {array.shape}')
            if array.dtype.kind == 'f' and not np.isfinite(array).all():
                raise ValueError(f'nonfinite {name}')
    if channels['body_poses_xyz_wxyz'].shape[1] != body_count:
        raise ValueError('body count differs from pile')
    ticks = np.rint(time / doc['control_dt_s']).astype(np.int64)
    if np.any(np.diff(ticks) <= 0) or not 0 <= controls - ticks[-1] < 1 / 30 / doc['control_dt_s'] + 1:
        raise ValueError('observations do not lie on the control clock')
    if 'tick_joint_positions_rad' in channels and not np.array_equal(
            channels['tick_joint_positions_rad'][ticks], channels['joint_positions_rad']):
        raise ValueError('tick and observation joint positions differ')


class Trajectory(Mapping):
    """One hash-verified recording. Channels decode on first use and are read-only."""

    def __init__(self, folder, piles, robots):
        self.folder = Path(folder)
        self._piles, self._robots = Path(piles), Path(robots)
        self.doc = json.loads((self.folder / 'trajectory.json').read_bytes())
        if self.doc.get('schema') != SCHEMA or self.folder.parent.name != self.doc.get('pile_id'):
            raise ValueError(f'not a canonical trajectory: {self.folder}')
        payload = (self.folder / 'motion.npz').read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.doc['motion_sha256']:
            raise ValueError(f'motion hash mismatch: {self.folder}')
        self._archive = np.load(io.BytesIO(payload), allow_pickle=False)
        self._decoded = {}

    def __getitem__(self, name):
        if name not in self._decoded:
            array = self._archive[name]
            array.flags.writeable = False
            self._decoded[name] = array
        return self._decoded[name]

    def __iter__(self):
        return iter(self._archive.files)

    def __len__(self):
        return len(self._archive.files)

    @cached_property
    def pile(self):
        path = self._piles / self.doc['pile_id'] / 'pile.json'
        pile = load_pile(path)
        if pile.sha256 != self.doc['pile_sha256']:
            raise ValueError(f'pile hash mismatch: {self.folder}')
        return pile

    @property
    def parts(self):
        """Catalog definition of each body, in body order."""
        return self.pile.parts

    @cached_property
    def command(self):
        """What the arm was told. Read goals here, never from ``doc``: older place goals are for the part's origin.

        The conversion moves such a goal by the way from the origin to the bounding-box centre of the piece as it
        finally lies, so the recorded placing error stays exactly the same.
        """
        command = self.doc['command']
        if command['phrase'] != 'place' or 'goal_point' in command:
            return command
        from so101.arm_planner import resting_centre  # Needs scipy, which readers of newer recordings can do without.

        target = command['target_index']
        pose = self['body_poses_xyz_wxyz'][-1, target]
        shift = resting_centre(self.pile.part_bytes[target], pose)[:2] - pose[:2]
        return {**command, 'goal_xy': (np.asarray(command['goal_xy'], float) + shift).tolist(), **BOX_GOAL}

    @property
    def target_part(self):
        return self.parts[self.command['target_index']]['part_id']

    @property
    def static_boxes(self):
        """Walls in the recorded robot frame: ``[centre, half size, wxyz]``."""
        return self.doc['static_boxes']

    @cached_property
    def observation_ticks(self):
        return np.rint(self['time_s'] / self.doc['control_dt_s']).astype(np.int64)

    @cached_property
    def joint_limits(self):
        checksum = self.doc['robot_sha256']
        if checksum is None:
            raise ValueError(f'recorder did not identify the robot model: {self.folder}')
        raw = (self._robots / f'robot-{checksum}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f'robot model hash mismatch: {checksum}')
        return np.asarray([joint['range'] for joint in json.loads(raw)['joints']])

    def validate(self):
        _validate(self.doc, self, len(self.parts))
        return self


def shared(data, name):
    """The data tree's folder ``name``: beside the recordings or, for a set kept apart further down, the nearest one above."""
    data = Path(data).absolute()
    return next((place / name for place in (data, *data.parents) if (place / name).is_dir()), data / name)


def load_trajectory(folder, *, piles=None, robots=None):
    """Open one recording; pile and robot roots default to the shared data tree."""
    folder = Path(folder).absolute()
    data = folder.parents[2]
    return Trajectory(folder, piles or shared(data, 'piles'), robots or shared(data, 'robot'))


def iter_trajectories(root):
    for path in sorted(Path(root).glob('pile_*/traj_*/trajectory.json')):
        yield load_trajectory(path.parent)


def save_trajectory(root, doc, channels, piles=None):
    """Validate, publish and read back one recording. Never overwrites a different one. ``piles`` defaults to the shared data tree's."""
    root = Path(root)
    pile = load_pile(Path(piles or shared(root.parent, 'piles')) / doc['pile_id'] / 'pile.json')
    if pile.sha256 != doc['pile_sha256']:
        raise ValueError('pile hash mismatch')
    doc = dict(doc, schema=SCHEMA)
    channels = {name: np.asarray(value) for name, value in channels.items()}
    _validate(doc, channels, len(pile.parts))
    folder = root / doc['pile_id'] / doc['trajectory_id']
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.new-', dir=folder.parent))
    try:
        np.savez_compressed(stage / 'motion.npz', **channels)
        doc['motion_sha256'] = hashlib.sha256((stage / 'motion.npz').read_bytes()).hexdigest()
        (stage / 'trajectory.json').write_text(json.dumps(doc, indent=1, allow_nan=False) + '\n')
        with np.load(stage / 'motion.npz', allow_pickle=False) as saved:
            for name, value in channels.items():
                back = saved[name]
                if back.dtype != value.dtype or back.shape != value.shape or back.tobytes() != value.tobytes():
                    raise ValueError(f'readback changed {name}')
        stage.chmod(0o755)
        if folder.exists():
            old = json.loads((folder / 'trajectory.json').read_bytes())
            if old != doc:
                raise ValueError(f'different trajectory already at {folder}')
        else:
            stage.rename(folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return folder


def encode_joints(radians, limits):
    """Policy units: five joints in degrees and the jaw as a percentage of its range."""
    radians = np.asarray(radians)
    if radians.shape[-1] != 6 or not np.isfinite(radians).all():
        raise ValueError('invalid joint values')
    encoded = np.rad2deg(radians).astype(np.float32)
    low, high = limits[-1]
    encoded[..., 5] = 100 * (radians[..., 5] - low) / (high - low)
    return encoded


def decode_joints(values, limits):
    """The inverse of ``encode_joints``: radians."""
    values = np.asarray(values, float)
    if values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError('invalid joint values')
    radians = np.deg2rad(values)
    low, high = limits[-1]
    radians[..., 5] = low + values[..., 5] / 100 * (high - low)
    return radians


def encode_actions(actions, last_applied, normalization):
    """Action targets in the units a policy predicts. ``actions`` is [..., step, 6], ``last_applied`` [..., 6].

    With ``offset_std`` in the statistics these are changes from the last applied command, each step in
    its own spread. Otherwise they are absolute.
    """
    if 'offset_std' in normalization:
        return (actions - np.asarray(last_applied)[..., None, :]) / np.asarray(normalization['offset_std'], np.float32)
    return (actions - np.asarray(normalization['action_mean'], np.float32)) / np.asarray(normalization['action_std'], np.float32)


def decode_actions(predicted, last_applied, normalization):
    """The inverse of ``encode_actions``: targets in policy units, degrees and percent."""
    if 'offset_std' in normalization:
        spread = np.asarray(normalization['offset_std'], np.float32)
        return predicted * spread[:predicted.shape[-2]] + np.asarray(last_applied)[..., None, :]
    return predicted * np.asarray(normalization['action_std'], np.float32) + np.asarray(normalization['action_mean'], np.float32)


def command_roles(phrase):
    return ['object', 'destination'] if phrase in ('place', 'push') else ['object']


def policy_rows(trajectory, start, stop):
    """Observation rows for SFT; requested actions are never replaced by applied ones."""
    ticks, limits = trajectory.observation_ticks, trajectory.joint_limits
    requested = trajectory['requested_joint_targets_rad']
    if 'applied_joint_targets_rad' not in trajectory:
        raise ValueError('recording has no applied controls')
    if trajectory.doc['control_dt_s'] != SFT_DT:
        raise ValueError('unexpected control interval')
    applied = trajectory['applied_joint_targets_rad']
    if not 0 <= start < stop <= len(ticks) or ticks[stop - 1] >= len(requested):
        raise ValueError('invalid observation range')
    picked = ticks[start:stop]
    states = encode_joints(trajectory['joint_positions_rad'][start:stop], limits)
    actions = encode_joints(requested[picked], limits)
    previous = encode_joints(applied[np.maximum(picked, 1) - 1], limits)
    roles, phase, time = command_roles(trajectory.command['phrase']), trajectory['tick_phase'], trajectory['time_s']
    return [dict(source_frame=start + i, tick=int(t), elapsed=float(time[start + i]), phase=str(phase[t]),
                 command_roles=list(roles), state=states[i].tolist(), action=actions[i].tolist(),
                 prior_valid=bool(t), previous_applied=previous[i].tolist() if t else None)
            for i, t in enumerate(picked)]
