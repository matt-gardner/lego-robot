"""SFT view: an index of training windows over canonical trajectories.

``data/sft/CURRENT.json`` names the active revision and
``data/sft/revisions/<revision>/collection.json`` is that revision. It selects
observation ranges, the held-out split, eligible window starts and the
normalization. It stores no motion, commands or poses; those always come from
``so101.trajectory_data``. The revision name is the SHA-256 of the file, so one
hash pins every field in it.

Segment keys look like ``pile_1003/traj_<id>/0-110`` and are identifiers, not
file system paths.
"""
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from so101.trajectory_data import iter_trajectories, load_trajectory, policy_rows

KIND = 'dense-wrist-entity-v1'
SCHEMA = 'lego-sft-view-v1'
HISTORY, HORIZON = 4, 50


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def rows_digest(rows):
    body = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows)
    return hashlib.sha256(body.encode()).hexdigest()


def starts(rows, history=HISTORY, horizon=HORIZON):
    """Offsets with real history and a full horizon; never padded or clipped."""
    return [i for i in range(history - 1, len(rows) - horizon)
            if all(row['prior_valid'] for row in rows[i - history + 1:i + 1])]


def continuous_ranges(trajectory):
    """Observation ranges that contain motion; windows never cross a removed wait.

    A wait needs a constant command and still joints and parts, for the whole
    stretch as well as per interval, so slow motion is not trimmed. Three
    observations of context stay on each side.
    """
    ticks, q = trajectory.observation_ticks, trajectory['joint_positions_rad']
    bodies, command = trajectory['body_poses_xyz_wxyz'], trajectory['requested_joint_targets_rad']
    hold = np.zeros(len(ticks) - 1, dtype=bool)
    for i, (low, high) in enumerate(zip(ticks[:-1], ticks[1:])):
        steady = np.max(np.ptp(command[max(0, low - 1):high], axis=0)) < 1e-8
        dots = np.abs((bodies[i + 1, :, 3:] * bodies[i, :, 3:]).sum(axis=1)).clip(0, 1)
        hold[i] = (steady and np.max(abs(q[i + 1] - q[i])) < .0005
                   and np.linalg.norm(bodies[i + 1, :, :3] - bodies[i, :, :3], axis=1).max() < .00005
                   and (2 * np.arccos(dots)).max() < np.deg2rad(.1))
    skip = np.zeros_like(hold)
    for low, high in np.flatnonzero(np.diff(np.r_[False, hold, False])).reshape(-1, 2):
        if high - low < 12:
            continue
        base = bodies[low]
        span = bodies[low:high + 1]
        turn = 2 * np.arccos(np.abs((span[:, :, 3:] * base[None, :, 3:]).sum(axis=2)).clip(0, 1)).max()
        if (np.linalg.norm(span[:, :, :3] - base[None, :, :3], axis=2).max() <= .0004 and turn <= np.deg2rad(.5)
                and abs(q[low:high + 1] - q[low]).max() <= .003):
            skip[low + 3:high - 3] = True
    keep = np.flatnonzero(~skip)
    chunks = np.split(keep, np.flatnonzero(np.diff(keep) > 1) + 1)
    ranges = [(int(c[0]), int(c[-1] + 1)) for c in chunks if len(c)]
    prefix = trajectory.doc['prefix_ticks']
    if trajectory.command['phrase'] == 'place' and prefix:
        # The shared pickup prefix belongs to the grasp recording; keep only its last history frames.
        cut = int(np.searchsorted(ticks, int(prefix))) - 3
        ranges = [(max(low, cut), high) for low, high in ranges]
    return [(low, high) for low, high in ranges if high - low >= HISTORY + HORIZON + 1]


def add_new(report, root, failed=None, only=None):
    """Add every eligible recording that ``report`` lacks. Returns the reason for each one left out.

    ``failed`` maps recording IDs that did not render to their error. ``only`` limits the
    additions to these recording hashes; an eligible recording outside it waits for the next call.
    """
    held = {report['recordings'][rid]['pile_sha256'] for rid in report['recordings']
            if any(key.startswith(report['recordings'][rid]['trajectory'] + '/') for key in report['validation_segments'])}
    blocked = {value for row in report['reserved_entries'] for value in (row['recording_sha256'], row['pile_sha256'], row['prefix_sha256']) if value}
    known = {row['recording_sha256'] for row in report['recordings'].values()}
    skipped = {}
    for trajectory in iter_trajectories(root):
        doc = trajectory.doc
        rid, command = doc['recording_id'], trajectory.command['phrase']
        if doc['recording_sha256'] in known:
            continue
        reason = (doc['sft_exclusion'] or (command not in ('view', 'grasp', 'place', 'push') and f'no {command} policy command')
                  or (doc['success'] is not True and 'not a confirmed success')
                  or ('applied_joint_targets_rad' not in trajectory and 'recorder saved no applied controls')
                  or ((doc['pile_sha256'] in held or blocked & {doc['pile_sha256'], doc['recording_sha256'], doc['prefix_sha256']})
                      and 'independent evaluation family')
                  or (rid in report['recordings'] and 'recording ID collision')
                  or (rid in (failed or {}) and f'render failed: {failed[rid]}'))
        added = {}
        if not reason:
            for low, high in continuous_ranges(trajectory.validate()):
                rows = policy_rows(trajectory, low, high)
                if offsets := starts(rows):
                    added[f"{doc['pile_id']}/{doc['trajectory_id']}/{low}-{high}"] = dict(
                        trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}", range=[low, high], offsets=offsets, rows_sha256=rows_digest(rows))
            reason = '' if added else 'no window with full history and horizon'
        if reason:
            skipped[rid] = reason
            continue
        if only is not None and doc['recording_sha256'] not in only:
            continue
        report['segments'].update(added)
        report['train_segments'].extend(added)
        report['recordings'][rid] = dict(command=command, group=f"seed_{doc['seed']}", trajectory=f"{doc['pile_id']}/{doc['trajectory_id']}",
                                         pile_sha256=doc['pile_sha256'], recording_sha256=doc['recording_sha256'], original_grade=None)
    report['summary'] = dict(train_segments=len(report['train_segments']), validation_segments=len(report['validation_segments']),
                             recordings=len(report['recordings']), excluded=dict(Counter(skipped.values())))
    return skipped


class SftView:
    def __init__(self, root):
        self.root = Path(root).absolute()
        body = (self.root / 'collection.json').read_bytes()
        self.revision = hashlib.sha256(body).hexdigest()
        self.report = report = json.loads(body)
        if report.get('schema') != SCHEMA or self.root.name != self.revision:
            raise ValueError(f'not a pinned SFT view: {self.root}')
        train, held = report['train_segments'], report['validation_segments']
        if set(train) & set(held) or {*train, *held} != set(report['segments']):
            raise ValueError('SFT split does not match its segments')
        report['successful_episodes'] = [*train, *held]
        self.trajectories = self.root.parents[2] / 'trajectories'
        self._open = OrderedDict()

    @property
    def split(self):
        return {'training': {'all': self.report['train_segments']}, 'validation': self.report['validation_segments']}

    @property
    def held_digest(self):
        """Identity of the evaluation set, independent of added training data."""
        return canonical_digest(sorted(self.report['validation_segments']))

    def trajectory(self, name):
        """Open ``pile_NNNN/traj_<id>``, keeping the few most recent recordings resident."""
        if name in self._open:
            self._open.move_to_end(name)
        else:
            self._open[name] = load_trajectory(self.trajectories / name)
            while len(self._open) > 8:
                self._open.popitem(last=False)
        return self._open[name]

    def segment(self, key):
        """Return ``(episode, rows)`` for one segment."""
        spec = self.report['segments'][key]
        trajectory = self.trajectory(spec['trajectory'])
        doc = trajectory.doc
        rows = policy_rows(trajectory, *spec['range'])
        if rows_digest(rows) != spec['rows_sha256']:
            raise ValueError(f'SFT rows changed: {key}')
        return dict(
            task=trajectory.command['phrase'], target=trajectory.command['target_index'],
            recording_id=doc['recording_id'], recording_sha256=doc['recording_sha256'],
            dense_recording=str(trajectory.folder), pair_id=f"dense:{doc['recording_id']}:{key.rsplit('/', 1)[1]}",
            scene_seed=doc['seed'], initial={'seed': doc['seed']},
            split='held' if key in self.report['validation_segments'] else 'train',
            original_grade=self.report['recordings'][doc['recording_id']]['original_grade'],
            range_observations=spec['range'], frames_sha256=spec['rows_sha256'], eligible_starts=len(starts(rows)),
        ), rows


def is_sft_view(root):
    path = Path(root) / 'collection.json'
    return path.is_file() and json.loads(path.read_bytes()).get('schema') == SCHEMA


def current(store):
    return json.loads((Path(store) / 'CURRENT.json').read_bytes())['revision']


def publish(store, report, *, activate=True):
    """Write an immutable revision, open every segment through it, then make it current.

    Only ``scripts/publish_sft_view.py`` should activate one: it first renders each new recording.
    """
    store = Path(store)
    body = (json.dumps(dict(report, schema=SCHEMA, kind=KIND), indent=1, sort_keys=True, allow_nan=False) + '\n').encode()
    revision = hashlib.sha256(body).hexdigest()
    folder = store / 'revisions' / revision
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / 'collection.json').exists():
        (folder / 'collection.json').write_bytes(body)
    view = SftView(folder)
    for key, spec in view.report['segments'].items():
        _, rows = view.segment(key)
        if not set(spec['offsets']) <= set(starts(rows)) or len(set(spec['offsets'])) != len(spec['offsets']):
            raise ValueError(f'ineligible window start: {key}')
    if not activate:
        return view
    descriptor, name = tempfile.mkstemp(dir=store)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump({'revision': revision}, stream)
    os.chmod(name, 0o644)
    os.replace(name, store / 'CURRENT.json')
    return view
