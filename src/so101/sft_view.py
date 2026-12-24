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

from so101.trajectory_data import encode_joints, iter_trajectories, load_trajectory, policy_rows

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


def continuous_ranges(trajectory, shortest=HISTORY + HORIZON + 1):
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
    if correction := trajectory.doc.get('correction'):
        # Before its decision the policy moved the arm. Those targets are never to be learned; the last three frames are history.
        cut = int(np.searchsorted(ticks, int(correction['decision_tick']))) - 3
        ranges = [(max(low, cut), high) for low, high in ranges]
    return [(low, high) for low, high in ranges if high - low >= shortest]


JOINTS = ('base rotation', 'shoulder lift', 'elbow', 'wrist flex', 'wrist roll', 'gripper')


def training_joints(report, root):
    """``{command: {'state': [N, 6], 'action': [N, 6]}}`` in policy units, over the training segments only."""
    ranges, rows = {}, {}
    for key in report['train_segments']:
        ranges.setdefault(report['segments'][key]['trajectory'], []).append(report['segments'][key]['range'])
    for name, spans in ranges.items():
        trajectory = load_trajectory(Path(root) / name)
        ticks, limits = trajectory.observation_ticks, trajectory.joint_limits
        own = rows.setdefault(trajectory.command['phrase'], {'state': [], 'action': []})
        for low, high in spans:
            own['state'].append(encode_joints(trajectory['joint_positions_rad'][low:high], limits))
            own['action'].append(encode_joints(trajectory['requested_joint_targets_rad'][ticks[low:high]], limits))
    return {command: {kind: np.concatenate(parts) for kind, parts in own.items()} for command, own in rows.items()}


def normalization(joints):
    """Mean and spread of state and action, with every command counting equally."""
    result = {}
    for kind in ('state', 'action'):
        values = [own[kind].astype(np.float64) for own in joints.values()]
        mean = np.mean([v.mean(0) for v in values], axis=0)
        spread = np.sqrt(np.mean([((v - mean) ** 2).mean(0) for v in values], axis=0))
        result |= {f'{kind}_mean': mean.tolist(), f'{kind}_std': np.maximum(spread, 1.).tolist()}
    return result


def same_normalization(one, other):
    """Whether two sets of statistics are identical as training uses them, in single precision."""
    return one.keys() == other.keys() and all(np.array_equal(np.asarray(one[k], np.float32), np.asarray(other[k], np.float32)) for k in one)


def offset_spread(report, root):
    """[step, joint] root mean square change from the last applied command, with every command counting equally."""
    totals = {}
    for key in report['train_segments']:
        spec = report['segments'][key]
        trajectory = load_trajectory(Path(root) / spec['trajectory'])
        ticks, limits = trajectory.observation_ticks[slice(*spec['range'])], trajectory.joint_limits
        targets = encode_joints(trajectory['requested_joint_targets_rad'][ticks], limits).astype(np.float64)
        applied = encode_joints(trajectory['applied_joint_targets_rad'][np.maximum(ticks, 1) - 1], limits)
        starts_at = np.asarray(spec['offsets'])
        change = targets[starts_at[:, None] + np.arange(HORIZON)] - applied[starts_at][:, None]
        own = totals.setdefault(trajectory.command['phrase'], [0, np.zeros((HORIZON, 6))])
        own[0] += len(change)
        own[1] += (change ** 2).sum(0)
    # A quarter of a degree keeps joints that stand still from being blown up.
    return np.maximum(np.sqrt(np.mean([total / count for count, total in totals.values()], axis=0)), .25)


def motion_statistics(report, root):
    """Spread of the gap between the last applied target and the measured joint, and of joint changes between frames.

    Every command counts equally. Includes the joint statistics needed to undo the normalization of the inputs.
    """
    totals = {}
    for key in report['train_segments']:
        spec = report['segments'][key]
        trajectory = load_trajectory(Path(root) / spec['trajectory'])
        ticks, limits = trajectory.observation_ticks[slice(*spec['range'])], trajectory.joint_limits
        state = encode_joints(trajectory['joint_positions_rad'][slice(*spec['range'])], limits).astype(np.float64)
        seen = ticks > 0  # Nothing was applied before the first observation.
        gap = encode_joints(trajectory['applied_joint_targets_rad'][ticks[seen] - 1], limits) - state[seen]
        change = np.diff(state, axis=0)
        own = totals.setdefault(trajectory.command['phrase'], np.zeros((5, 6)))
        own += [np.full(6, len(gap)), gap.sum(0), (gap ** 2).sum(0), np.full(6, len(change)), (change ** 2).sum(0)]
    count, first, second, changes, squares = np.transpose(list(totals.values()), (1, 0, 2))
    mean = (first / count).mean(0)
    # A twentieth of a degree keeps joints that hardly move from being blown up.
    gap_std = np.maximum(np.sqrt(np.maximum((second / count).mean(0) - mean ** 2, 0)), .05)
    change_std = np.maximum(np.sqrt((squares / changes).mean(0)), .05)
    joints = {name: list(map(float, report['normalization'][name])) for name in ('state_mean', 'state_std', 'action_mean', 'action_std')}
    return dict(joints, gap_mean=mean.tolist(), gap_std=gap_std.tolist(), change_std=change_std.tolist())


def normalization_warnings(used, joints, ratio=1.5, far=5., share=.01):
    """What a run that uses the statistics ``used`` should know about the present training data."""
    actual, warnings = normalization(joints), []
    for kind in ('state', 'action'):
        mean, spread = np.asarray(used[f'{kind}_mean']), np.asarray(used[f'{kind}_std'])
        beyond = np.mean([(np.abs(own[kind] - mean) > far * spread).mean(0) for own in joints.values()], axis=0)
        for i, joint in enumerate(JOINTS):
            change = actual[f'{kind}_std'][i] / spread[i]
            if not 1 / ratio <= change <= ratio:
                warnings.append(f'{joint} {kind}: spread is {change:.1f}x the one used for training')
            if beyond[i] > share:
                warnings.append(f'{joint} {kind}: {100 * beyond[i]:.1f}% of values lie beyond {far:g} spreads')
    return warnings


def reserve_validation(report, piles):
    """Hold out piles, ``{pile_id: pile_sha256}``. Their recordings can only ever enter validation."""
    if report.get('validation_closed'):
        raise ValueError('the validation set is closed')
    seen = {row['pile_sha256'] for row in (*report['recordings'].values(), *report['reserved_entries'])}
    if used := sorted(name for name, sha in piles.items() if sha in seen):
        raise ValueError(f'already recorded on or reserved: {used}')
    if old := sorted(name for name, sha in piles.items() if sha in report.get('retired_validation_piles', {}).values()):
        raise ValueError(f'once validation, now training: {old}')
    report.setdefault('validation_piles', {}).update(piles)
    report['reserved_entries'].extend(dict(pile_sha256=sha, prefix_sha256=None, recording_sha256=None, seed=None) for _, sha in sorted(piles.items()))


def retire_validation(report, names):
    """Turn whole validation piles into training piles, for good. Returns how many recordings moved, by command.

    Every recording on them moves at once, because recordings on one pile are too alike to split. The piles are
    remembered, so they can never be reserved again. Piles of the original evaluation families cannot be retired.
    """
    piles = report.get('validation_piles', {})
    if unknown := sorted(set(names) - set(piles)):
        raise ValueError(f'not a validation pile: {unknown}')
    going = {name: piles[name] for name in sorted(set(names))}
    moved = {row['trajectory']: row['command'] for row in report['recordings'].values() if row['pile_sha256'] in going.values()}
    leaving = [key for key in report['validation_segments'] if report['segments'][key]['trajectory'] in moved]
    if any(row['pile_sha256'] in going.values() and row.get('prefix_sha256') for row in report['reserved_entries']):
        raise ValueError('a reserved recording shares its start with another one; retire that by hand')
    report['validation_segments'] = [key for key in report['validation_segments'] if key not in set(leaving)]
    report['train_segments'] += leaving
    report['reserved_entries'] = [row for row in report['reserved_entries'] if row['pile_sha256'] not in going.values()]
    report['validation_piles'] = {name: sha for name, sha in piles.items() if name not in going}
    report.setdefault('retired_validation_piles', {}).update(going)
    report['summary'].update(train_segments=len(report['train_segments']), validation_segments=len(report['validation_segments']))
    return Counter(moved.values())


WAITING = 'waits until the validation set is open'


def next_validation_piles(store):
    """``{pile_id: pile_sha256}`` picked for validation while a run is going. They join when the set is next opened."""
    path = Path(store) / 'next_validation_piles.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def held_sets(store):
    """``{set name: {pile_id: pile_sha256}}`` kept for future validation sets. ``validation_piles.py`` manages them."""
    path = Path(store) / 'held_piles.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def upcoming_piles(store):
    """Every pile kept for a later validation set, whether it is in the next one or in a named one after that."""
    held = {name: sha for piles in held_sets(store).values() for name, sha in piles.items()}  # Read first: sets move from here to the next one.
    return {**held, **next_validation_piles(store)}


def add_new(report, root, failed=None, only=None):
    """Add every eligible recording that ``report`` lacks. Returns the reason for each one left out.

    A recording on a ``validation_piles`` pile joins the validation set until that set is closed;
    every other new recording joins training.

    ``failed`` maps recording IDs that must stay out to the reason. ``only`` limits the
    additions to these recording hashes; an eligible recording outside it waits for the next call.
    """
    held = {report['recordings'][rid]['pile_sha256'] for rid in report['recordings']
            if any(key.startswith(report['recordings'][rid]['trajectory'] + '/') for key in report['validation_segments'])}
    blocked = {value for row in report['reserved_entries'] for value in (row['recording_sha256'], row['pile_sha256'], row['prefix_sha256']) if value}
    known = {row['recording_sha256'] for row in report['recordings'].values()}
    validation = set() if report.get('validation_closed') else set(report.get('validation_piles', {}).values())
    waiting = (set(report.get('validation_piles', {}).values()) - validation) | set(upcoming_piles(Path(root).parent / 'sft').values())
    skipped = {}
    for trajectory in iter_trajectories(root):
        doc = trajectory.doc
        rid, command = doc['recording_id'], trajectory.command['phrase']
        if doc['recording_sha256'] in known:
            continue
        reason = (doc['sft_exclusion'] or ('correction' in doc and 'a correction, which has a view of its own') or (command not in ('view', 'grasp', 'place', 'push') and f'no {command} policy command')
                  or (doc['success'] is not True and 'not a confirmed success')
                  or ('applied_joint_targets_rad' not in trajectory and 'recorder saved no applied controls')
                  or (doc['pile_sha256'] in waiting and f'{WAITING}: {command}')
                  or (doc['pile_sha256'] not in validation and (doc['pile_sha256'] in held or blocked & {doc['pile_sha256'], doc['recording_sha256'], doc['prefix_sha256']})
                      and 'independent evaluation family')
                  or (rid in report['recordings'] and 'recording ID collision')
                  or (rid in (failed or {}) and failed[rid]))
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
        report['validation_segments' if doc['pile_sha256'] in validation else 'train_segments'].extend(added)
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
        piles = {row['trajectory']: row['pile_sha256'] for row in report['recordings'].values()}
        reserved = {row['pile_sha256'] for row in report['reserved_entries']} | {piles[key.rsplit('/', 1)[0]] for key in held}
        if leaked := sorted(key for key in train if piles[key.rsplit('/', 1)[0]] in reserved):
            raise ValueError(f'training uses a held-out pile: {leaked[:3]}')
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

    Only ``scripts/publish_sft_view.py`` should activate one with new recordings: it renders each first.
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
