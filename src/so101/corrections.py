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
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from so101.sft_view import HISTORY, HORIZON, SftView, continuous_ranges, publish, rows_digest, starts, upcoming_piles
from so101.trajectory_data import encode_actions, iter_trajectories, policy_rows

# When in a grasp the planner took over, and how often each is drawn. Hovering beside the piece is what the policy cannot leave.
MOMENTS = {'hovering': .4, 'late': .3, 'early': .15, 'close and lift': .15}
# A place has two more: the piece is held near its goal and not yet lowered, or was set down beside it. The others share the rest as above.
NEAR = {'near goal': .25 * 2 / 3, 'set down beside': .25 / 3}
NEAR_GOAL, AT_GOAL, HELD_UP = .030, .010, .005  # Metres: as near as counts, the recorder's tolerance, lowest point above the table while carried.
EVALUATION = 'evaluation only'
# Grasps first: they fail most, and every place begins with one.
COMMANDS = {'grasp': .5, 'place': .2, 'push': .2, 'view': .1}
LARGEST = 8.  # Most a target may differ from the one applied before it, in the usual spreads of its row. The error is squared, so one far beyond would rule its batch.
TARGETS = 4  # Most targets of one state in a batch.
SHUT = -.1  # An order to the jaws below this closes them.
CLOSING = {'in place': True, 'open beside': False}  # The states of a twin that stand at the same moment with open jaws, and whether the hand is right already.
HOLDING = {'holds': True, 'moving': True, 'missed': False, 'dropped': False}  # The same after closing or pushing: the piece came along, so go on, or it did not, so try again.
ELSEWHERE = .002  # Radians: what the other joints may differ where only the hand was rolled.
SETTLED, STAYS = 1e-6, 1e-4  # Metres and parts of a quaternion: what the other pieces of a turned scene may differ, and its target move.
NEEDED = ('attempt', 'decision', 'decision_tick', 'kind')


def decision_frame(trajectory):
    """The camera frame at which the planner took over."""
    tick = trajectory.doc['correction']['decision_tick']
    frame = int(np.searchsorted(trajectory.observation_ticks, tick))
    if type(tick) is not int or frame >= len(trajectory.observation_ticks) or trajectory.observation_ticks[frame] != tick:
        raise ValueError(f'decision_tick {tick} is not on a camera frame')
    return frame


NAMED = {'hover': 'hovering', 'down beside': 'hovering', 'down turned': 'hovering', 'other piece': 'hovering', 'stands ready': 'hovering', 'under way': 'early', 'closing': 'late', 'missed': 'late', 'blocked': 'late', 'wandering': 'late', 'elsewhere': 'late', 'before touching': 'late', 'last free': 'late', 'right already': 'late'}  # How the corrections of own attempts call the moments before the piece is held; nothing of these is 'close and lift'.


def moment(entry):
    """The entry's own ``moment``, or what its decision says: the third and later ones are late."""
    name = entry.get('moment') or ('early' if entry['decision'] < 2 else 'late')
    return NAMED.get(name, name)


def shares_of(command, closing=None):
    """How often each moment of a command is drawn. ``closing`` replaces the share of 'close and lift'; the others keep their proportions."""
    moments = MOMENTS
    if closing is not None:
        if not 0 <= closing < 1:
            raise ValueError('the share of close and lift lies from 0 to below 1')
        moments = {name: closing if name == 'close and lift' else share * (1 - closing) / (1 - MOMENTS['close and lift']) for name, share in MOMENTS.items()}
    return moments if command != 'place' else {**{name: share * (1 - sum(NEAR.values())) for name, share in moments.items()}, **NEAR}


def moment_near_goal(trajectory):
    """For a place whose planner took over near the goal, which of the two moments of ``NEAR`` it was; otherwise None."""
    if trajectory.command['phrase'] != 'place':
        return None
    from so101.arm_planner import TABLE_Z, box_centre, rotation, surface_points

    target, frame = trajectory.command['target_index'], decision_frame(trajectory)
    cloud, poses = surface_points(trajectory.pile.part_bytes[target]), trajectory['body_poses_xyz_wxyz'][:frame + 1, target]
    now = cloud @ rotation(poses[-1][3:]).T + poses[-1][:3]
    away, height = float(np.linalg.norm(box_centre(now)[:2] - np.asarray(trajectory.command['goal_xy']))), float(now[:, 2].min() - TABLE_Z)
    if away > NEAR_GOAL:
        return None
    if height > HELD_UP:
        return 'near goal' if poses[-1, 2] - poses[0, 2] > .01 else None  # A piece that lies on others is not held.
    return 'set down beside' if away > AT_GOAL and (poses[:, 2] - poses[0, 2]).max() > .01 else None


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


def turned_difference(first, other):
    """Why two recordings are not one scene with only the target piece turned before anything moved, or ''.

    Up to the decision the arm, its orders and every other piece are the same, and the target lies still. The pile settles
    anew with the turned piece, so the others may differ by ``SETTLED``, far less than a picture or box can show.
    In a crowd the target may turn together with pieces beside it: ``turned.together`` names them, the same in every
    recording of the scene, and they and the target must then be one rigid body, turned about the vertical.
    """
    tick, frame, target = first.doc['correction']['decision_tick'], decision_frame(first), first.command['target_index']
    if (first.command, first.doc['pile_sha256'], tick) != (other.command, other.doc['pile_sha256'], other.doc['correction']['decision_tick']):
        return 'another command, pile or decision than the others of its turned scene'
    for name, end in (('time_s', frame + 1), ('joint_positions_rad', frame + 1), ('arm_poses_xyz_wxyz', frame + 1), ('requested_joint_targets_rad', tick),
                      ('applied_joint_targets_rad', tick), ('tick_joint_positions_rad', tick + 1), ('tick_joint_velocities_rad_s', tick + 1)):
        if (name in first) != (name in other) or name in first and not np.array_equal(first[name][:end], other[name][:end]):
            return 'its arm differs from the others of its turned scene'
    one, two = (t['body_poses_xyz_wxyz'][:frame + 1] for t in (first, other))
    block = first.doc['correction']['turned'].get('together') or []
    if block != (other.doc['correction']['turned'].get('together') or []):
        return 'another block of pieces than the others of its turned scene'
    if target in block or len(set(block)) != len(block) or not all(isinstance(i, int) and 0 <= i < one.shape[1] for i in block):
        return 'its block of pieces turned together is not a list of other pieces'
    apart = [target, *block]
    if one.shape != two.shape or np.abs(np.delete(one, apart, 1) - np.delete(two, apart, 1)).max(initial=0.) > SETTLED:
        return 'another piece than the target differs from the others of its turned scene'
    if any(np.abs(poses[:, target] - poses[:1, target]).max() > STAYS for poses in (one, two)):
        return 'its target moves before the decision'
    return block and block_difference(one.astype(float), two.astype(float), target, block) or ''


def hand_difference(first, other):
    """Why two recordings are not one untouched pile with only the hand rolled differently at the decision, or ''. For heaps, where no piece can be turned."""
    if any('turned' in t.doc['correction'] or 'turned_hand' not in t.doc['correction'] for t in (first, other)):
        return 'its scene turns a piece and a hand'
    if (first.command, first.doc['pile_sha256']) != (other.command, other.doc['pile_sha256']):
        return 'another command or pile than the others of its turned scene'
    (here, one), (there, two) = ((frame, t['body_poses_xyz_wxyz'][:frame + 1]) for t in (first, other) for frame in [decision_frame(t)])
    if one.shape[1:] != two.shape[1:] or np.abs(one[-1] - two[-1]).max() > SETTLED:
        return 'its pile differs from the others of its turned scene'
    if any(np.abs(poses[:, first.command['target_index']] - poses[0, first.command['target_index']]).max() > STAYS for poses in (one, two)):
        return 'its target moves before the decision'
    apart = np.abs(first['joint_positions_rad'][here] - other['joint_positions_rad'][there])
    return 'more than the roll of its hand differs from the others of its turned scene' if np.delete(apart, 4).max() > ELSEWHERE else ''


def block_difference(one, two, target, block):
    """Why the pieces ``block`` and ``target`` are not one rigid body that was turned about the vertical between the poses ``one`` and ``two`` ([frame, body, 7]), or ''."""
    if any(np.abs(poses[:, block] - poses[:1, block]).max() > STAYS for poses in (one, two)):
        return 'a piece of its turned block moves before the decision'
    here, there = (Rotation.from_quat(np.roll(poses[0, target, 3:], -1)) for poses in (one, two))
    tilt = (there * here.inv()).as_quat()  # x, y, z, w: about the vertical only z and w.
    if np.abs(tilt[:2]).max() > STAYS or abs(one[0, target, 2] - two[0, target, 2]) > STAYS:
        return 'its block is not turned about the vertical'
    for i in block:
        places, turns = [], []
        for poses, own in ((one, here), (two, there)):
            places.append(own.inv().apply(poses[0, i, :3] - poses[0, target, :3]))
            turns.append((own.inv() * Rotation.from_quat(np.roll(poses[0, i, 3:], -1))).as_quat())
        if np.dot(*turns) < 0:  # The same attitude has two quaternions.
            turns[1] = -turns[1]
        if np.abs(places[0] - places[1]).max() > SETTLED or np.abs(turns[0] - turns[1]).max() > SETTLED:
            return 'a piece of its turned block does not turn with the target'
    return ''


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
    if moment(entry) not in {**MOMENTS, **NEAR}:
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


def twin_of(correction):
    """The name of the twin a correction belongs to and its side, True where the hand only goes on; or two times None."""
    closing = correction.get('closing') or {}
    for kind, name, side in (('closing', closing.get('twin'), CLOSING.get(closing.get('state'))), ('holding', correction.get('twin'), HOLDING.get(correction.get('made')))):
        if name and side is not None:
            return f'{kind} {name}', side
    return None, None


def twin_difference(first, other):
    """Why two recordings are not twins, two states of the hand and piece that ask for different things, or ''. The moment and the task are the same."""
    ours, theirs = ((t.command, t.doc['pile_sha256'], t.doc['correction']['decision_tick']) for t in (first, other))
    return '' if ours == theirs else 'another command, pile or decision than its twin'


def publish_corrections(root, main, evaluation=False, newest=(), set_weights=None, stays=None):
    """Make the view of all corrections in ``root/trajectories``, with the scaling and the held-out piles of the view ``main``.

    ``newest`` names the recordings, ``pile/trajectory``, that training may draw apart from the older ones. As a dict it
    also names the set of each; the sets that have the drawn command then count the same, whatever their size, or as
    ``set_weights`` says: ``{name: weight}``, 1 for those it does not name.
    ``stays``, ``{name: True or False}``, marks lies of turned scenes at which the hand is right already, or not; training then
    draws one of each from a scene. Twins (``twin_of``: jaws open in the right place or beside it, jaws shut on the piece or on nothing)
    become such marked scenes by themselves, so ``turned`` scenes per batch bring both sides together, as scenes, not as states with several targets.
    Returns the view and the reason for each recording left out; ``jumping_windows`` in its report counts the windows
    left out of recordings that are used. ``evaluation`` makes a view of states on validation
    piles instead, which no trainer opens.
    """
    root, skipped, names, states, scenes = Path(root), {}, set(), {}, {}
    report = dict(segments={}, train_segments=[], validation_segments=[], recordings={}, reserved_entries=[] if evaluation else main.report['reserved_entries'], prefix_audit=[],
                  normalization=main.report['normalization'], validation_closed=True, made_for=main.revision, corrections={}, jumping_windows={}, **({'set_weights': dict(set_weights)} if set_weights else {}), **({'use': EVALUATION} if evaluation else {}))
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
        hand = ((doc.get('correction') or {}).get('turned_hand') or {}).get('id')
        turned = ((doc.get('correction') or {}).get('turned') or {}).get('id') or hand
        closing = (doc.get('correction') or {}).get('closing') or {}
        twin, side = twin_of(doc.get('correction') or {})
        if not reason and twin:
            reason = 'a twin cannot also be a turned scene' if turned else twin_difference(scenes.setdefault(twin, trajectory), trajectory)
        if not reason and turned:
            reason = 'it belongs to a state with several targets and to a turned scene' if state else (hand_difference if hand else turned_difference)(scenes.setdefault(turned, trajectory), trajectory)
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
        report['corrections'][rid] = dict({key: doc['correction'][key] for key in NEEDED}, decision_frame=frame, moment=moment_near_goal(trajectory) or moment(doc['correction']), weights=doc['correction'].get('weights'), same_state=None if twin else (doc['correction'].get('same_state') or {}).get('id'),
                                          **({'turned': twin, 'stay': side} if twin else {}), **({'closing_state': closing['state']} if closing.get('state') else {}),
                                          **({'turned': turned} if turned else {}), **({'stay': bool(stays[name])} if turned and name in (stays or ()) else {}), **({'newest': newest[name] if isinstance(newest, dict) else True} if name in newest else {}))
    if not report['recordings']:
        raise ValueError(f'no usable correction in {root}: {dict(Counter(skipped.values()))}')
    report['summary'] = dict(train_segments=len(report['train_segments']), validation_segments=0, recordings=len(report['recordings']), excluded=dict(Counter(skipped.values())))
    (root / 'sft').mkdir(exist_ok=True)
    return publish(root / 'sft', report), skipped


class CorrectionWindows:
    """Which windows to learn from next.

    Some of a batch, ``groups``, are states with all their targets (up to ``TARGETS``), each beginning at the decision. The
    rest are single windows: with the chance ``at_decision`` from the decision itself, where policy and planner part,
    otherwise from a later frame, where the arm is already under way.

    For either, first the command is drawn, by the shares ``COMMANDS``, then the moment, by ``shares_of``, each among those
    the set has. Then every attempt counts the same, however many corrections it has: each round goes through all of
    them in a new order. Repeatable, and it continues from a saved state.
    """

    def __init__(self, snapshot, seed=0, at_decision=.5, groups=0, closing=None, turned=0, newest=0., reserved=None, instead=None):
        """``instead``: ``dict(sets=[names], count=n, of=[names])``. In every batch up to ``n`` single grasps from the older
        recordings, then from the newest sets ``of``, give way to windows of the named newest ``sets``, which come in no other way.
        Which of the sets is drawn follows their weights; within one, each attempt comes once per round.
        A list of such rules serves several commands: each may name its ``command``, otherwise grasp, and moments to ``keep``,
        whose windows do not give way. Or ``dict(portions=[dict(sets=[names], count=n, at_decision=p)], of=[names], least_other=n)``:
        so many windows of every batch come from these sets, see ``_with_portions``."""
        self.instead = instead
        self.portions, self.of = [], ()
        if isinstance(instead, dict) and 'portions' in instead:
            # Fixed portions of every batch, whatever their command, see ``_with_portions``.
            self.portions, self.of, self.least = instead['portions'], instead.get('of', ()), instead.get('least_other', 0)
            names = [name for portion in self.portions for name in portion['sets']]
            if set(instead) - {'portions', 'of', 'least_other', 'home'} or not self.portions or any(set(p) - {'sets', 'count', 'at_decision'} or type(p['count']) is not int or p['count'] < 1 or not p['sets'] for p in self.portions) or len(set(names)) < len(names) or set(names) & {reserved, *self.of} or turned:
                raise ValueError('portions need sets and counts, no name twice, and no turned scenes')
        # ``swap``: dict(sets, count, limit, at_decision, kinds). The batch is drawn as if these sets did not exist; then up to ``count`` of its single
        # windows give way to windows of these sets of the same command and kind, so every kind keeps its share. See ``_swapped``.
        self.swap = instead['swap'] if isinstance(instead, dict) and 'swap' in instead else None
        # ``scenes``, beside ``swap``: dict(sets, count, lies). ``count`` more scenes in every batch, whose lies differ only in how the piece lies: always one at
        # which the hand is right already and up to ``lies`` - 1 for which it turns. They are drawn in no other way; the rest of the batch is what it is without them.
        # ``noisy``: the share of these scenes whose noised actions are nearly pure noise, so that the turn can only be read from the picture. ``roll``: how much
        # more the wrist's roll counts in them until the jaws close.
        self.more = instead.get('scenes') if self.swap is not None else None
        self.used, self.kinds = Counter(), {}
        if self.more is not None and (not {'sets', 'count', 'lies'} <= set(self.more) <= {'sets', 'count', 'lies', 'noisy', 'roll'} or not 0 <= self.more.get('noisy', 0) <= 1 or not 1 <= self.more.get('roll', 1) <= 20 or not self.more['sets'] or set(self.more['sets']) & {reserved, *self.swap['sets']} or self.more['count'] < 1 or not 2 <= self.more['lies'] <= TARGETS):
            raise ValueError('scenes need sets of their own, a count, and two lies or more')
        self.lies, self.lies_rng = defaultdict(lambda: ([], [])), np.random.default_rng([seed, 3])  # By scene: the windows at which the hand stays, and those for which it turns.
        if self.swap is not None:
            if set(instead) - {'scenes'} != {'swap'} or set(self.swap) - {'skip'} != {'sets', 'count', 'limit', 'at_decision', 'kinds'} or not self.swap['sets'] or min(self.swap['count'], self.swap['limit']) < 1 or reserved in self.swap['sets'] or turned:
                raise ValueError('swap stands alone and needs sets, count, limit, at_decision and kinds, without turned scenes')
            self.kinds = json.loads(Path(self.swap['kinds']).read_text())
        self.apart = bool(self.portions or self.swap)  # Sets that are no rule for one command.
        # ``home``: dict(file, frames, count). So many grasps that begin ``frames`` or more before the jaws close stay in the batch, if it has them.
        home = (instead or {}).get('home') if self.portions else None
        self.home, self.home_count = set(), 0 if home is None else home['count']
        if home is not None:
            closes = {rid: row['closes'] for rid, row in json.loads(Path(home['file']).read_text()).items() if row['closes'] is not None}
            for key, (_, command, segment, _, _) in snapshot.data.items():
                if command == 'grasp' and closes.get(snapshot.segments[segment][0]['recording_id'], -1) - int(key.rsplit(':', 1)[1]) >= home['frames']:
                    self.home.add(key)
        self.rules = [] if instead is None or self.apart else [instead] if isinstance(instead, dict) else list(instead)
        self.rule_of = {name: portion for portion in (self.portions or [self.swap] * bool(self.swap)) for name in portion['sets']}  # The rule of every set that comes in no other way.
        if instead is not None and not self.apart:
            if turned:
                raise ValueError('instead does not go with turned scenes')
            given_up = {name for rule in self.rules for name in rule.get('of', ())}
            for rule in self.rules or [{}]:
                if not {'sets', 'count', 'of'} <= set(rule) <= {'sets', 'count', 'of', 'command', 'keep'} or not rule['sets'] or type(rule['count']) is not int or rule['count'] < 1 or set(rule['sets']) & {reserved, *given_up, *self.rule_of}:
                    raise ValueError('instead needs sets, a count and of, and no name in two of them')
                if rule.get('command', 'grasp') not in COMMANDS or set(rule.get('keep', ())) - {*MOMENTS, *NEAR}:
                    raise ValueError(f'instead names an unknown command or moment: {rule}')
                self.rule_of.update(dict.fromkeys(rule['sets'], rule))
        self.stock, self.rounds, self.from_set = {}, {}, {}  # The windows of those sets by attempt, what is left of each round, and the set of every other window.
        self.stock_rng = None if instead is None else np.random.default_rng([seed, 2])
        self.reserved = reserved  # A named newest set of which every batch gets one whole state, and which is drawn in no other way.
        self.kept, self.order = defaultdict(list), []  # Its states, and those still to come in this round.
        self.own_rng = None if reserved is None else np.random.default_rng([seed, 1])  # So the other draws do not depend on it.
        self.set_weights = snapshot.view.report.get('set_weights') or {}  # How much a named newest set counts among those that have the drawn command; 1 for the others.
        self.full_from = snapshot.view.report.get('full_from', 1)  # Attempts or states from which a newest set, or a moment, gets its whole share; 1: always.
        if not self.full_from >= 1:
            raise ValueError('full_from is a number of attempts or states, at least 1')
        self.newest = newest  # Share of the draws from the recordings the view calls its newest; the others then come from the older ones.
        self.turned = turned  # Scenes per batch that come with several turns of their target, in place of single windows of their command.
        self.closing = closing  # Share of 'close and lift' among single windows; states with several targets rarely have that moment.
        entries = snapshot.view.report.get('corrections')
        if not entries:
            raise ValueError('not a view of corrections')
        self.rng, self.at_decision, self.groups, self.queue = np.random.default_rng(seed), at_decision, groups, {}
        self.pin, self.pools, self.where, self.command = snapshot.revision, {}, {}, {}
        self.states, self.state_of = defaultdict(list), {}  # Windows that begin in the same state, with different targets.
        self.scenes = defaultdict(list)  # And those that begin alike but for how the target lies.
        if turned and not any(entry.get('turned') for entry in entries.values()):
            raise ValueError('this set has no turned scenes')
        if newest and not any(entry.get('newest') for entry in entries.values()):
            raise ValueError('this set names no newest recordings')
        if wrong := {name: weight for name, weight in self.set_weights.items() if not 0 < weight < 1000 or name not in {entry.get('newest') for entry in entries.values()}}:
            raise ValueError(f'weights of unknown sets, or not positive: {wrong}')
        fresh = {}  # Windows of the newest recordings, while they are drawn apart, and the pool of their set.
        self.stays = {rid: entry['stay'] for rid, entry in entries.items() if 'stay' in entry}  # Marked lies of turned scenes: whether the hand is right already.
        self.stay = {}  # The same by the window of the decision.
        for key, (_, command, segment, _, _) in snapshot.data.items():
            rid, frame = snapshot.segments[segment][0]['recording_id'], int(key.rsplit(':', 1)[1])
            entry = entries[rid]
            self.where[key], self.command[key] = entry.get('moment', 'late'), command
            if reserved is not None and entry.get('newest') == reserved:
                if entry.get('same_state') and frame == entry['decision_frame']:
                    self.kept[entry['same_state']].append(key)
                    self.state_of[key] = entry['same_state']
                continue
            if self.more is not None and entry.get('newest') in self.more['sets']:
                if not entry.get('turned') or 'stay' not in entry:
                    raise ValueError(f'{rid} is no marked lie of a turned scene')
                if frame == entry['decision_frame']:
                    self.lies[entry['turned']][0 if entry['stay'] else 1].append(key)
                    self.state_of[key] = f"turned {entry['turned']}"
                continue
            if instead is not None:
                self.from_set[key] = entry.get('newest')
                if entry.get('newest') in self.rule_of:
                    if not self.apart and command != (wanted := self.rule_of[entry['newest']].get('command', 'grasp')):
                        raise ValueError(f'{rid} is no {wanted}, and only windows of the same command give way')
                    first, later = self.stock.setdefault(entry['newest'], {}).setdefault(rid if self.apart else entry['attempt'], ([], []))
                    (first if frame == entry['decision_frame'] else later).append(key)
                    continue
            if newest and entry.get('newest'):
                fresh[key] = 'newest' if entry['newest'] is True else f"newest {entry['newest']}"
            pool = self.pools.setdefault(f'single {fresh[key]}' if key in fresh else 'single', {}).setdefault(command, {}).setdefault(self.where[key], defaultdict(dict))
            # The turns of one scene count as one attempt, or they would crowd out the others.
            first, later = pool[f"turned {entry['turned']}" if entry.get('turned') else entry['attempt']].setdefault(rid, ([], []))
            if entry.get('turned') and frame == entry['decision_frame']:
                self.scenes[entry['turned']].append(key)
                if 'stay' in entry:
                    self.stay[key] = entry['stay']
                self.state_of[key] = f"turned {entry['turned']}"
            if entry.get('same_state') and frame == entry['decision_frame']:
                self.states[entry['same_state']].append(key)
                self.state_of[key] = entry['same_state']
            (first if frame == entry['decision_frame'] else later).append(key)
        for kind, state, keys in [('group', *item) for item in self.states.items()] + [('turned', *item) for item in self.scenes.items()]:
            if kind == 'turned' and any(key in self.stay for key in keys) and {self.stay.get(key) for key in keys} != {True, False}:
                continue  # A marked scene that lost one side would teach only to turn, or only to stay.
            if len(keys) > 1:  # A state counts for the command and moment of each of its targets.
                side = ' '.join([kind, *sorted({fresh[key] for key in keys if key in fresh})[:1]])  # A state that got new answers is new as a whole.
                for key in keys:
                    self.pools.setdefault(side, {}).setdefault(self.command[key], {}).setdefault(self.where[key], {})[state] = keys

        if reserved is not None:
            self.kept = {state: keys for state, keys in sorted(self.kept.items()) if len(keys) > 1}
            if not self.kept:
                raise ValueError(f'this set has no states with several targets named {reserved!r}')
        if missing := set(self.rule_of) - set(self.stock):
            raise ValueError(f'the view has no newest sets named {sorted(missing)}')
        self.lies = {scene: tuple(map(sorted, sides)) for scene, sides in sorted(self.lies.items()) if all(sides)}  # One that lost a side would teach only to turn, or only to stay.
        if self.more is not None and len(self.lies) < self.more['count']:
            raise ValueError('too few scenes with both sides')
        self.recording = {key: snapshot.segments[segment][0]['recording_id'] for key, (_, _, segment, _, _) in snapshot.data.items()} if self.swap else {}
        self.of_kind = defaultdict(lambda: defaultdict(lambda: ([], [])))  # The windows of the swapped sets by command and kind, then recording: those of the decision, and later ones.
        if self.swap:
            for name in sorted(self.swap['sets']):
                for rid, sides in self.stock[name].items():
                    for side, keys in enumerate(sides):
                        for key in keys:
                            self.of_kind[self.command[key], self.kind_of(key)][rid][side].append(key)
            batches, size = self.swap.get('skip', (0, 1))  # What the run before drew from the same set with the same seed; the draw goes on from there instead of beginning again.
            swap, self.swap, more, self.more = self.swap, None, self.more, None
            for _ in range(batches):
                self.draw(size)
            self.swap, self.more = swap, more

    def kind_of(self, key):
        """What a window shows, by its own first frame: the last kind of its recording that has begun. ``kinds``: ``{recording id: [[first frame, name], ...]}``, in order."""
        rows = self.kinds.get(self.recording[key])
        if not rows:
            return None
        frame = int(key.rsplit(':', 1)[1])
        return next((name for begins, name in reversed(rows) if begins <= frame), rows[0][1])

    def _swapped(self, chosen, singles):
        """``chosen`` with windows of the swapped sets in place of single windows of the same command and kind. The least used recording comes first, none more than ``limit`` times."""
        chosen, left = list(chosen), self.swap['count']
        for place in self.stock_rng.permutation(np.arange(singles, len(chosen))):
            kind = self.kind_of(chosen[place])
            own = {} if kind is None else self.of_kind.get((self.command[chosen[place]], kind), {})
            able = [rid for rid in sorted(own) if self.used[rid] < self.swap['limit'] and any(key not in chosen for side in own[rid] for key in side)]
            if not left or not able:
                continue
            least = min(self.used[rid] for rid in able)
            able = [rid for rid in able if self.used[rid] == least]
            rid = able[self.stock_rng.integers(len(able))]
            first, later = own[rid]
            wanted, other = (first, later) if self.stock_rng.random() < self.swap['at_decision'] else (later, first)
            keys = [key for key in wanted if key not in chosen] or [key for key in other if key not in chosen]
            chosen[place] = keys[self.stock_rng.integers(len(keys))]
            self.used[rid] += 1
            left -= 1
        return chosen

    def _give_way(self, chosen, singles):
        """``chosen`` with windows of the ``instead`` sets in place of some of its single windows of the same command; ``singles``: where the single windows begin."""
        for rule in self.rules:
            command, keep = rule.get('command', 'grasp'), rule.get('keep', ())
            places = [place for source in (None, *rule['of']) for place in range(singles, len(chosen)) if self.command[chosen[place]] == command and self.where[chosen[place]] not in keep and self.from_set.get(chosen[place]) == source]
            names = sorted(rule['sets'])
            weights = np.array([self.set_weights.get(name, 1.) for name in names])
            for place in places[:rule['count']]:
                name = names[self.stock_rng.choice(len(names), p=weights / weights.sum())]
                if not self.rounds.get(name):
                    attempts = sorted(self.stock[name])
                    self.rounds[name] = [attempts[i] for i in self.stock_rng.permutation(len(attempts))]
                first, later = self.stock[name][self.rounds[name].pop()]
                wanted, other = (first, later) if self.stock_rng.random() < self.at_decision else (later, first)
                left = [key for key in wanted if key not in chosen] or [key for key in other if key not in chosen]
                if left:
                    chosen[place] = left[self.stock_rng.integers(len(left))]
        return chosen

    def _with_portions(self, chosen, singles):
        """``chosen`` with a fixed number of windows from the sets of each portion, in place of as many others. These go first:
        older single grasps, then those of the sets ``of``, single places away from their goal, windows of states with several
        answers, and pushes and views as long as ``least_other`` of them stay; last places near the goal and 'close and lift'.
        Within a set each recording comes once per round."""
        chosen, count = list(chosen), sum(portion['count'] for portion in self.portions)
        gone, home = [], [i for i, key in enumerate(chosen) if key in self.home][:self.home_count]
        fixed = range(sum(1 for key in chosen if self.reserved is not None and key not in self.from_set))  # The reserved state stands first and stays whole.
        if len(chosen) - len(fixed) < count:
            raise ValueError('no room for the portions beside the reserved state')

        def leave(places, last=False):
            gone.extend(place for place in places if place not in gone and place not in fixed and (last or place not in home) and len(gone) < count)

        def places(command, close=False, near=False, group=False, source=...):
            return [i for i, key in enumerate(chosen) if self.command[key] in command and (i < singles) == group and (self.where[key] == 'close and lift') == close and (self.where[key] in NEAR) == near and (source is ... or self.from_set.get(key) == source)]

        for source in (None, *self.of):
            leave(places(['grasp'], source=source))
        leave(places(['grasp']))
        leave(places(['place']))
        leave(places(['grasp', 'place'], group=True)[::-1])
        other = [i for i, key in enumerate(chosen) if self.command[key] in ('push', 'view')]
        leave(other[::-1][:max(0, len(other) - self.least)])
        leave([i for near, close in ((True, False), (False, True)) for group in (False, True) for i in places(['grasp', 'place'], close, near, group)])
        leave(range(len(chosen))[::-1], last=True)
        chosen = [key for i, key in enumerate(chosen) if i not in gone]
        for portion in self.portions:
            names = sorted(portion['sets'])
            weights = np.array([self.set_weights.get(name, 1.) for name in names])
            for _ in range(portion['count']):
                name = names[self.stock_rng.choice(len(names), p=weights / weights.sum())]
                if not self.rounds.get(name):
                    own = sorted(self.stock[name])
                    self.rounds[name] = [own[i] for i in self.stock_rng.permutation(len(own))]
                first, later = self.stock[name][self.rounds[name].pop()]
                wanted, other = (first, later) if self.stock_rng.random() < portion.get('at_decision', self.at_decision) else (later, first)
                left = [key for key in wanted if key not in chosen] or [key for key in other if key not in chosen]
                if not left:  # A tiny set: any window of it that is not in the batch yet.
                    left = [key for windows in self.stock[name].values() for part in windows for key in part if key not in chosen]
                chosen.append(left[self.stock_rng.integers(len(left))])
        return chosen

    def _reserved(self):
        """One state of the reserved set with its targets. Each round goes through all of them in a new order."""
        if not self.order:
            names = list(self.kept)
            self.order = [names[i] for i in self.own_rng.permutation(len(names))]
        keys = self.kept[self.order.pop()]
        return [keys[i] for i in self.own_rng.permutation(len(keys))][:TARGETS]

    def _filled(self, entries):
        """How much of its share a newest set, or a moment, gets: all of it from ``full_from`` attempts or states on, less in proportion below, so that no single one comes up again and again."""
        return min(1., entries / self.full_from)

    def _next(self, kind):
        """The next entry of a pool: an attempt's recordings, or the windows of a state."""
        name = kind
        pool = self.pools.get(kind, {})  # Empty if there are only newest ones.
        shares = COMMANDS
        for level in range(2):
            if self.newest and level == 0:
                # The command is drawn from all there is, so a newest set without some command does not change the shares.
                fresh = {name: own for name, own in self.pools.items() if name.startswith(f'{kind} newest')}
                names = sorted(pool.keys() | {command for own in fresh.values() for command in own})
                weights = np.array([shares[n] for n in names])
                chosen = names[self.rng.choice(len(names), p=weights / weights.sum())]
                sets = sorted(name for name, own in fresh.items() if chosen in own)
                if sets and (chosen not in pool or self.rng.random() < self.newest):
                    own = np.array([self.set_weights.get(name.partition(' newest ')[2], 1.) * self._filled(sum(map(len, fresh[name][chosen].values()))) for name in sets])
                    name = sets[0] if len(sets) == 1 else sets[self.rng.integers(len(sets))] if (own == own[0]).all() else sets[self.rng.choice(len(sets), p=own / own.sum())]
                    pool = fresh[name]
                pool, name = pool[chosen], f'{name}/{chosen}'
                continue
            shares = shares if level == 0 else shares_of(chosen, self.closing if kind == 'single' else None)
            names = sorted(pool)
            weights = np.array([shares[n] * self._filled(len(pool[n])) for n in names])
            chosen = names[self.rng.choice(len(names), p=weights / weights.sum())]
            pool, name = pool[chosen], f'{name}/{chosen}'
        queue = self.queue.setdefault(name, [])
        if not queue:
            names = sorted(pool)
            queue += [names[i] for i in self.rng.permutation(len(names))]
        return pool[queue.pop()]

    def draw(self, count):
        """``count`` different windows; those of one state stand together."""
        if count > len(self.where):
            raise ValueError(f'there are only {len(self.where)} windows')
        if self.more is not None:
            more, self.more = self.more, None
            try:
                usual = self.draw(count - more['count'] * more['lies'])
            finally:
                self.more = more
            return usual + self._more_scenes(count - len(usual))
        chosen, taken = [] if self.reserved is None else self._reserved()[:count], set()
        if any(name == 'group' or name.startswith('group newest') for name in self.pools):
            for _ in range(20 * self.groups):  # A state may come up twice; a small set may have too few.
                if len(taken) == self.groups:
                    break
                keys = self._next('group')
                state = self.state_of[keys[0]]
                room = count - len(chosen)
                if state not in taken and room > 1:
                    taken.add(state)
                    chosen += [keys[i] for i in self.rng.permutation(len(keys))][:min(TARGETS, room)]
        singles = len(chosen)
        while len(chosen) < count:
            own = self._next('single')
            names = sorted(own)
            sides = [[rid for rid in names if self.stays.get(rid) is side] for side in (True, False)]
            if all(sides):  # A turned scene with marked lies: staying and turning come equally often, however many lies of each it has.
                names = sides[self.rng.integers(2)]
            first, later = own[names[self.rng.integers(len(names))]]
            wanted, other = (first, later) if self.rng.random() < self.at_decision else (later, first)
            left = [key for key in wanted if key not in chosen] or [key for key in other if key not in chosen]
            if left:
                chosen.append(left[self.rng.integers(len(left))])
        if self.swap:
            return self._swapped(chosen, singles)
        if self.portions:
            return self._with_portions(chosen, singles)
        if self.instead is not None:
            return self._give_way(chosen, singles)
        return self._with_turned(chosen) if self.turned else chosen

    def _more_scenes(self, room):
        """Exactly ``room`` windows of whole scenes, the least used first. A scene with fewer lies than asked for leaves its room to one more scene; the last one may lose lies for which the hand turns, never the one at which it stays."""
        own, taken = [], set()
        while len(own) < room:
            left = room - len(own)
            free = [scene for scene in self.lies if scene not in taken and (left != 3 or self.more['lies'] < 3 or len(self.lies[scene][1]) > 1)] or [scene for scene in self.lies if scene not in taken]
            least = min(self.used[f'turned {scene}'] for scene in free)
            free = [scene for scene in free if self.used[f'turned {scene}'] == least]
            scene = free[self.lies_rng.integers(len(free))]
            taken.add(scene)
            stay, turn = ([side[i] for i in self.lies_rng.permutation(len(side))] for side in self.lies[scene])
            most = min(self.more['lies'], 1 + len(turn), left)
            own += [stay[0], *turn[:most - 1 - (left - most == 1 and most > 2)]]  # No single window is left at the end.
            self.used[f'turned {scene}'] += 1
        return own

    def _one_of_each(self, keys):
        """Of a turned scene whose lies are marked: one at which the hand stays and one for which it turns. Without marks, or with one kind only, all of ``keys``."""
        sides = [next((key for key in keys if self.stay.get(key) is side), None) for side in (True, False)]
        return keys if None in sides else sides

    def _with_turned(self, chosen):
        """``chosen`` with whole turned scenes in place of as many single windows, those of the same command first, so that the commands keep their shares."""
        grouped = Counter(map(self.state_of.get, chosen))
        fixed = [key for key in chosen if self.state_of.get(key) in self.states and grouped[self.state_of[key]] > 1]
        single, scenes = [key for key in chosen if key not in fixed], {}
        for _ in range(20 * self.turned):
            if len(scenes) == self.turned:
                break
            keys = self._next('turned')
            scene = self.state_of[keys[0]]
            keys = self._one_of_each([keys[i] for i in self.rng.permutation(len(keys))])[:TARGETS]
            room = len(single) - sum(map(len, scenes.values()))
            if scene not in scenes and room > 1:
                scenes[scene] = keys[:room]
        own = [key for keys in scenes.values() for key in keys]
        commands = {self.command[key] for key in own}
        single = sorted((key for key in single if key not in own), key=lambda key: self.command[key] in commands)  # Stable; the last are given up.
        return fixed + own + single[:len(chosen) - len(fixed) - len(own)]

    def state(self):
        state = dict(pin=self.pin, rng=self.rng.bit_generator.state, queue={name: list(queue) for name, queue in self.queue.items()})
        if self.instead is not None:
            state['instead'] = dict(settings=self.instead, rng=self.stock_rng.bit_generator.state, rounds={name: list(left) for name, left in self.rounds.items()})
            if self.swap:
                state['instead']['used'] = dict(self.used)
            if self.more is not None:
                state['instead']['lies_rng'] = self.lies_rng.bit_generator.state
        return state if self.reserved is None else dict(state, reserved=dict(name=self.reserved, rng=self.own_rng.bit_generator.state, order=list(self.order)))

    def restore(self, state):
        if state['pin'] != self.pin:
            raise ValueError('the state belongs to another view of corrections')
        if (state.get('reserved') or {}).get('name') != self.reserved:
            raise ValueError('the state belongs to another reserved set')
        if (state.get('instead') or {}).get('settings') != self.instead:
            raise ValueError('the state belongs to other sets that take the place of older grasps')
        if self.instead is not None:
            self.stock_rng.bit_generator.state, self.rounds = state['instead']['rng'], {name: list(left) for name, left in state['instead']['rounds'].items()}
            self.used = Counter(state['instead'].get('used', {}))
            if self.more is not None:
                self.lies_rng.bit_generator.state = state['instead']['lies_rng']
        self.rng.bit_generator.state, self.queue = state['rng'], {name: list(queue) for name, queue in state['queue'].items()}
        if self.reserved is not None:
            self.own_rng.bit_generator.state, self.order = state['reserved']['rng'], list(state['reserved']['order'])


class CorrectionBatches:
    """Rendered batches of corrections, in the form the training loss takes. ``pool`` renders; by default one process of its own.

    ``make_dataset(root)`` opens the view with the model's own scaling, as for the main view. Windows are never shifted
    off the path: these states are off it already.
    """

    def __init__(self, store, make_dataset, *, seed=0, at_decision=.5, groups=0, closing=None, turned=0, newest=0., reserved=None, instead=None, workers=1, renderer=None, pool=None, use=None, restart_bytes=None):
        from so101.control_model.rolling_native_loader import DatasetBridge
        from so101.control_model.rolling_resident import Snapshot

        self.snapshot = Snapshot(store)
        if self.snapshot.view.report.get('use') != use:
            raise ValueError(f"this set is for {self.snapshot.view.report.get('use') or 'training'}")
        self.windows = CorrectionWindows(self.snapshot, seed, at_decision, groups, closing, turned, newest, reserved, instead)
        dataset = make_dataset(self.snapshot.root)
        self.index = {f"{dataset.episodes[episode][1]['recording_sha256']}:{frame}": i for i, ((episode, _), frame) in enumerate(zip(dataset.samples, dataset.first_frames, strict=True))}
        if self.index.keys() != self.snapshot.data.keys():
            raise ValueError('data set and view hold different windows')
        if pool is None:
            from so101.control_model.dense_render_pool import DenseRenderPool

            pool = DenseRenderPool(nslots=workers, catalog=self.snapshot.root, renderer=renderer, restart_bytes=restart_bytes)
        self.pool, self.workers, self.count, self.batches = pool, workers, 0, 0
        self.bridge = DatasetBridge(dataset, pool)
        self.bridge.catalog = str(self.snapshot.root)

    def packets(self, keys):
        """One rendered packet per window, in the given order."""
        self.batches += 1
        found, waiting = {}, list(enumerate(keys))[::-1]
        busy = {}
        while waiting or busy:
            for slot in range(self.workers):
                if slot not in busy and waiting:
                    place, key = waiting.pop()
                    self.count += 1
                    self.bridge.submit(slot, self.count, self.index[key], self.snapshot.data[key][0], self.count & 0xffffffff, attempt=f'{self.batches}:{self.windows.state_of.get(key, key.split(":")[0])}')  # Windows of one state are told the same.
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
        self.drawn = dict(Counter(f'{self.windows.command[key]}, {self.windows.where[key]}' for key in keys), groups=len(self.windows.state_of.keys() & keys and {s for s in map(self.windows.state_of.get, keys) if s and sum(self.windows.state_of.get(k) == s for k in keys) > 1}))
        batch = default_collate([packet['sample'] for packet in self.packets(keys)])
        batch['images'] = batch['images'].float().div_(255)
        # Windows of one state get the same noise, so only the target tells their answers apart.
        states = [self.windows.state_of.get(key, key) for key in keys]
        batch['noise_of'] = torch.tensor([states.index(state) for state in states])
        more = self.windows.more or {}
        if 'noisy' in more or 'roll' in more:  # How the scenes that differ only in how the piece lies are taught, see ``CorrectionWindows``.
            scene = [i >= len(keys) - more['count'] * more['lies'] for i in range(len(keys))]
            batch['noisy'] = torch.tensor([more.get('noisy', 0.) * there for there in scene])
            batch['roll_weight'] = torch.stack([torch.where(torch.arange(batch['actions'].shape[1]) <= self.closes(key), float(more.get('roll', 1.)), 1.) if there else torch.ones(batch['actions'].shape[1]) for key, there in zip(keys, scene)])
        return batch

    def closes(self, key):
        """The step of the window at which the jaws are told to close, or its length."""
        rid, frame = self.snapshot.segments[self.snapshot.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])
        trajectory = self.snapshot.view.trajectory(self.snapshot.view.report['recordings'][rid]['trajectory'])
        asked, ticks = np.asarray(trajectory['requested_joint_targets_rad'])[:, 5], np.asarray(trajectory.observation_ticks[frame:frame + 50])
        shut = np.flatnonzero(asked[ticks[ticks < len(asked)]] < SHUT)
        return int(shut[0]) if len(shut) else 50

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
