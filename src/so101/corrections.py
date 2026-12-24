"""Corrections: what our planner would have done from a state that the policy reached, as training examples.

A correction is an ordinary recording (``so101.trajectory_data``) of one uninterrupted simulated episode: the policy's own
motion up to one of its decisions, then the planner's to the end of the grasp. Its ``correction`` entry says where the
planner took over. Everything before is what the policy saw and did; it may be history of an example, never its target.

A set of corrections lives apart from the recordings, in ``data/corrections/<set>/trajectories``, and gets an SFT view of
its own in ``data/corrections/<set>/sft``. So the usual loader reads it: the same rows, labels, rendering and scaling as
for any recording. The main view never takes a correction in. See docs/PLANNER_CORRECTIONS.md.
"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np

from so101.sft_view import HISTORY, HORIZON, SftView, continuous_ranges, publish, rows_digest, starts, upcoming_piles
from so101.trajectory_data import encode_actions, iter_trajectories, policy_rows

# When in a grasp the planner took over, and how often each is drawn. Hovering beside the piece is what the policy cannot leave.
MOMENTS = {'hovering': .4, 'late': .3, 'early': .15, 'close and lift': .15}
EVALUATION = 'evaluation only'
LARGEST = 8.  # Most a target may differ from the one applied before it, in the usual spreads of its row. The error is squared, so one far beyond would rule its batch.
TARGETS = 4  # Most targets of one state in a batch.
NEEDED = ('attempt', 'decision', 'decision_tick', 'kind')


def decision_frame(trajectory):
    """The camera frame at which the planner took over."""
    tick = trajectory.doc['correction']['decision_tick']
    frame = int(np.searchsorted(trajectory.observation_ticks, tick))
    if type(tick) is not int or frame >= len(trajectory.observation_ticks) or trajectory.observation_ticks[frame] != tick:
        raise ValueError(f'decision_tick {tick} is not on a camera frame')
    return frame


def moment(entry):
    """The entry's own ``moment``, or what its decision says: the third and later ones are late."""
    return entry.get('moment') or ('early' if entry['decision'] < 2 else 'late')


def windows_of(trajectory):
    """``[((low, high), rows, offsets)]``: observation ranges with the windows that may be learned from, from the decision on.

    As for any recording a longer standstill is cut out, with one exception. "You are nearly there: move a little and
    stay" is a correction too, so windows that begin before the arm first comes to rest run on into the recorded hold.
    """
    frame, found, have = decision_frame(trajectory), [], set()
    for low, high in continuous_ranges(trajectory):
        rows = policy_rows(trajectory, low, high)
        offsets = [i for i in starts(rows) if low + i >= frame]
        if offsets:
            found.append(((low, high), rows, offsets))
            have |= {low + i for i in offsets}
    # The range the decision is in ends three frames into the first standstill after it.
    ranges = continuous_ranges(trajectory, shortest=1)
    moving = next(((low, high) for low, high in ranges if low <= frame < high), None)
    end = len(trajectory.observation_ticks)
    if moving and any(low > moving[1] for low, _ in ranges):
        low, rest = max(moving[0], frame - HISTORY + 1), moving[1] - 3
        high = min(end, rest + HORIZON + 2)
        while trajectory.observation_ticks[high - 1] >= len(trajectory['requested_joint_targets_rad']):
            high -= 1
        rows = policy_rows(trajectory, low, high)
        offsets = [i for i in starts(rows) if frame <= low + i <= rest and low + i not in have]
        if offsets:
            found.append(((low, high), rows, offsets))
    return found


def within_reach(rows, offsets, normalization):
    """The windows whose arm targets the model can be asked for: none further than ``LARGEST`` spreads from where the order was."""
    if 'offset_std' not in normalization:
        return offsets
    actions, before = np.array([row['action'] for row in rows], np.float32), [row['previous_applied'] for row in rows]
    return [i for i in offsets if np.abs(encode_actions(actions[i:i + HORIZON], np.asarray(before[i], np.float32), normalization)[:, :5]).max() <= LARGEST]


def beginning(trajectory):
    """Digest of everything up to the decision: what recordings of one state with different targets must share to the bit."""
    tick, frame = trajectory.doc['correction']['decision_tick'], decision_frame(trajectory)
    found = hashlib.sha256(trajectory.doc['pile_sha256'].encode() + str(tick).encode())
    for name, end in (('time_s', frame + 1), ('joint_positions_rad', frame + 1), ('arm_poses_xyz_wxyz', frame + 1), ('body_poses_xyz_wxyz', frame + 1),
                      ('requested_joint_targets_rad', tick), ('applied_joint_targets_rad', tick), ('tick_joint_positions_rad', tick + 1), ('tick_joint_velocities_rad_s', tick + 1)):
        if name in trajectory:
            found.update(name.encode() + np.ascontiguousarray(trajectory[name][:end]).tobytes())
    return found.hexdigest()


def refusal(trajectory, main, waiting=(), evaluation=False):
    """Why this recording cannot be used as a correction beside the view ``main``, or ''. With ``evaluation`` only validation piles are."""
    doc, report = trajectory.doc, main.report
    entry = doc.get('correction')
    if not entry:
        return 'not a correction'
    if missing := [name for name in NEEDED if entry.get(name) is None]:
        return f'its correction entry lacks {", ".join(missing)}'
    if evaluation and entry.get('use') != EVALUATION:
        return 'not marked for evaluation'
    if entry.get('use') and not evaluation:
        return f"kept for {entry['use']}"
    if entry.get('weights') is None and entry.get('source_state') != 'recording':
        return 'its correction entry names no weights'
    if doc['sft_exclusion']:
        return doc['sft_exclusion']
    if doc['success'] is not True:
        return 'not a confirmed success'
    if 'applied_joint_targets_rad' not in trajectory:
        return 'recorder saved no applied controls'
    if moment(entry) not in MOMENTS:
        return f'unknown moment {moment(entry)!r}'
    if entry.get('state_repeats') is not True:
        return 'the state at the decision is not the one the policy reached'
    held = {row['pile_sha256'] for row in report['reserved_entries']} | set(report.get('validation_piles', {}).values()) | set(waiting)
    validation = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
    held |= {row['pile_sha256'] for row in report['recordings'].values() if row['trajectory'] in validation}
    if evaluation:
        if doc['pile_sha256'] not in {row['pile_sha256'] for row in report['recordings'].values() if row['trajectory'] in validation} | set(report.get('validation_piles', {}).values()):
            return 'its pile is not in the validation set'
    elif doc['pile_sha256'] in held:
        return 'its pile is kept for validation'
    if doc['recording_sha256'] in {row['recording_sha256'] for row in report['recordings'].values()}:
        return 'it has the identity of an ordinary recording'
    try:
        if decision_frame(trajectory) < HISTORY - 1:
            return 'too little history before the decision'
    except ValueError as error:
        return str(error)
    return ''


def publish_corrections(root, main, evaluation=False):
    """Make the view of all corrections in ``root/trajectories``, with the scaling and the held-out piles of the view ``main``.

    Returns the view and the reason for each recording left out; ``jumping_windows`` in its report counts the windows
    left out of recordings that are used. ``evaluation`` makes a view of states on validation
    piles instead, which no trainer opens.
    """
    root, skipped, names, states = Path(root), {}, set(), {}
    report = dict(segments={}, train_segments=[], validation_segments=[], recordings={}, reserved_entries=main.report['reserved_entries'], prefix_audit=[],
                  normalization=main.report['normalization'], validation_closed=True, made_for=main.revision, corrections={}, jumping_windows={}, **({'use': EVALUATION} if evaluation else {}))
    waiting = upcoming_piles(main.root.parents[1]).values()
    for trajectory in iter_trajectories(root / 'trajectories'):
        doc = trajectory.doc
        rid, name = doc['recording_id'], f"{doc['pile_id']}/{doc['trajectory_id']}"
        reason = refusal(trajectory.validate(), main, waiting, evaluation)
        if not reason and (rid in names or doc['recording_sha256'] in names):
            reason = 'another correction has the same identity'
        state = (doc.get('correction') or {}).get('same_state')
        if not reason and state and states.setdefault(state['id'], beginning(trajectory)) != beginning(trajectory):
            reason = 'its beginning differs from the others of the same state'
        added = {}
        if not reason:
            frame = decision_frame(trajectory)
            jumps = 0
            for (low, high), rows, offsets in windows_of(trajectory):
                usable = within_reach(rows, offsets, report['normalization'])
                jumps += len(offsets) - len(usable)
                if not (offsets := usable):
                    continue
                added[f'{name}/{low}-{high}'] = dict(trajectory=name, range=[low, high], offsets=offsets, rows_sha256=rows_digest(rows))
            reason = '' if added else 'every window asks for a jump' if jumps else f'less than {HORIZON + 2} frames of the planner'
        if reason:
            skipped[rid if rid not in skipped else name] = reason
            continue
        if jumps:
            report['jumping_windows'][rid] = jumps
        names |= {rid, doc['recording_sha256']}
        report['segments'].update(added)
        report['train_segments'].extend(added)
        report['recordings'][rid] = dict(command=trajectory.command['phrase'], group=f"seed_{doc['seed']}", trajectory=name, pile_sha256=doc['pile_sha256'],
                                         recording_sha256=doc['recording_sha256'], original_grade=None)
        report['corrections'][rid] = dict({key: doc['correction'][key] for key in NEEDED}, decision_frame=frame, moment=moment(doc['correction']), weights=doc['correction'].get('weights'), same_state=(doc['correction'].get('same_state') or {}).get('id'))
    if not report['recordings']:
        raise ValueError(f'no usable correction in {root}: {dict(Counter(skipped.values()))}')
    report['summary'] = dict(train_segments=len(report['train_segments']), validation_segments=0, recordings=len(report['recordings']), excluded=dict(Counter(skipped.values())))
    (root / 'sft').mkdir(exist_ok=True)
    return publish(root / 'sft', report), skipped


class CorrectionWindows:
    """Which windows to learn from next.

    First the moment, by the shares ``MOMENTS`` among those the set has. Within a moment every attempt counts the same,
    however many corrections it has: each round goes through all its attempts in a new order.
    With the chance ``at_decision`` the window starts at the decision itself, where policy and planner part; otherwise
    at a later frame, where the arm is already under way. Repeatable, and it continues from a saved state.
    """

    def __init__(self, snapshot, seed=0, at_decision=.5):
        entries = snapshot.view.report.get('corrections')
        if not entries:
            raise ValueError('not a view of corrections')
        self.rng, self.at_decision, self.queue = np.random.default_rng(seed), at_decision, {}
        self.pin, self.moments, self.where = snapshot.revision, {}, {}
        self.states, self.state_of = defaultdict(list), {}  # Windows that begin in the same state, with different targets.
        for key, (_, _, segment, _, _) in snapshot.data.items():
            rid, frame = snapshot.segments[segment][0]['recording_id'], int(key.rsplit(':', 1)[1])
            entry = entries[rid]
            name = entry.get('moment', 'late')
            first, later = self.moments.setdefault(name, defaultdict(dict))[entry['attempt']].setdefault(rid, ([], []))
            self.where[key] = name
            if entry.get('same_state') and frame == entry['decision_frame']:
                self.states[entry['same_state']].append(key)
                self.state_of[key] = entry['same_state']
            (first if frame == entry['decision_frame'] else later).append(key)

    def draw(self, count):
        """``count`` different windows."""
        most = len(self.where)
        if count > most:
            raise ValueError(f'there are only {most} windows')
        chosen, kinds = [], sorted(self.moments)
        shares = np.array([MOMENTS[name] for name in kinds])
        while len(chosen) < count:
            name = kinds[self.rng.choice(len(kinds), p=shares / shares.sum())]
            attempts, queue = self.moments[name], self.queue.setdefault(name, [])
            if not queue:
                names = sorted(attempts)
                queue += [names[i] for i in self.rng.permutation(len(names))]
            own = attempts[queue.pop()]
            first, later = own[sorted(own)[self.rng.integers(len(own))]]
            wanted, other = (first, later) if self.rng.random() < self.at_decision else (later, first)
            left = [key for key in wanted if key not in chosen] or [key for key in other if key not in chosen]
            if left:
                chosen.append(key := left[self.rng.integers(len(left))])
                # The other targets of the same state come along, so that one batch asks for all of them.
                others = [other for other in self.states.get(self.state_of.get(key), ()) if other not in chosen]
                chosen += [others[i] for i in self.rng.permutation(len(others))][:min(TARGETS - 1, count - len(chosen))]
        return chosen

    def state(self):
        return dict(pin=self.pin, rng=self.rng.bit_generator.state, queue={name: list(queue) for name, queue in self.queue.items()})

    def restore(self, state):
        if state['pin'] != self.pin:
            raise ValueError('the state belongs to another view of corrections')
        self.rng.bit_generator.state, self.queue = state['rng'], {name: list(queue) for name, queue in state['queue'].items()}


class CorrectionBatches:
    """Rendered batches of corrections, in the form the training loss takes. ``pool`` renders; by default one process of its own.

    ``make_dataset(root)`` opens the view with the model's own scaling, as for the main view. Windows are never shifted
    off the path: these states are off it already.
    """

    def __init__(self, store, make_dataset, *, seed=0, at_decision=.5, workers=1, renderer=None, pool=None, use=None):
        from so101.control_model.rolling_native_loader import DatasetBridge
        from so101.control_model.rolling_resident import Snapshot

        self.snapshot = Snapshot(store)
        if self.snapshot.view.report.get('use') != use:
            raise ValueError(f"this set is for {self.snapshot.view.report.get('use') or 'training'}")
        self.windows = CorrectionWindows(self.snapshot, seed, at_decision)
        dataset = make_dataset(self.snapshot.root)
        self.index = {f"{dataset.episodes[episode][1]['recording_sha256']}:{frame}": i for i, ((episode, _), frame) in enumerate(zip(dataset.samples, dataset.first_frames, strict=True))}
        if self.index.keys() != self.snapshot.data.keys():
            raise ValueError('data set and view hold different windows')
        if pool is None:
            from so101.control_model.dense_render_pool import DenseRenderPool

            pool = DenseRenderPool(nslots=workers, catalog=self.snapshot.root, renderer=renderer)
        self.pool, self.workers, self.count = pool, workers, 0
        self.bridge = DatasetBridge(dataset, pool)
        self.bridge.catalog = str(self.snapshot.root)

    def packets(self, keys):
        """One rendered packet per window, in the given order."""
        found, waiting = {}, list(enumerate(keys))[::-1]
        busy = {}
        while waiting or busy:
            for slot in range(self.workers):
                if slot not in busy and waiting:
                    place, key = waiting.pop()
                    self.count += 1
                    self.bridge.submit(slot, self.count, self.index[key], self.snapshot.data[key][0], self.count & 0xffffffff)
                    busy[slot] = place
            for slot, place in list(busy.items()):
                if len(busy) == 1 or self.pool.poll_ready(slot):
                    found[place] = self.bridge.receive(slot, timeout=360)
                    del busy[slot]
        return [found[place] for place in range(len(keys))]

    def batch(self, count):
        import torch
        from torch.utils.data import default_collate

        keys = self.windows.draw(count)
        self.drawn = dict(Counter(self.windows.where[key] for key in keys))
        batch = default_collate([packet['sample'] for packet in self.packets(keys)])
        batch['images'] = batch['images'].float().div_(255)
        # Windows of one state get the same noise, so only the target tells their answers apart.
        states = [self.windows.state_of.get(key, key) for key in keys]
        batch['noise_of'] = torch.tensor([states.index(state) for state in states])
        return batch

    def close(self):
        self.pool.close()


class Prefetched:
    """The next batch of corrections is rendered while the model trains on the present one.

    ``state`` belongs to the batches handed out so far, so a run continued from it repeats none and misses none.
    """

    def __init__(self, batches, count, state=None):
        from concurrent.futures import ThreadPoolExecutor

        self.batches, self.count = batches, count
        if state is not None and state['pin'] == batches.windows.pin:  # A newer set of corrections starts its own order.
            batches.windows.restore(state)
        self.state, self.moments, self.thread = batches.windows.state(), {}, ThreadPoolExecutor(1)
        self.coming = self.thread.submit(self._make)

    def _make(self):
        batch = self.batches.batch(self.count)
        return batch, self.batches.windows.state(), self.batches.drawn

    def next(self):
        batch, self.state, self.moments = self.coming.result()
        self.coming = self.thread.submit(self._make)
        return batch

    def close(self):
        self.coming.cancel()
        self.thread.shutdown(wait=True, cancel_futures=True)
        self.batches.close()


SAME = ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')


def input_difference(sample, seen, decision):
    """How far a rebuilt input is from what the policy saw: ``{name: largest difference}``, for pictures also the share of values that differ.

    ``seen`` is the attempt's file of decisions, whose arrays have one row per decision.
    """
    found = {name: float(np.abs(np.asarray(sample[name], float) - np.asarray(seen[name][decision], float)).max()) for name in SAME}
    one, two = np.asarray(sample['images']).astype(int), np.asarray(seen['images'][decision]).astype(int)
    return dict(found, images=int(np.abs(one - two).max()), images_share=float((one != two).mean()))


def open_main(data):
    """The current main view of a data tree."""
    from so101.sft_view import current

    store = Path(data) / 'sft'
    return SftView(store / 'revisions' / current(store))
