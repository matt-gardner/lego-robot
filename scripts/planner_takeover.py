"""At every decision of a policy's grasp attempts: what would the scripted planner do from there, and would it work?

usage: planner_takeover.py DATA ATTEMPTS.json OUT [--processes 8] [--tries 4] [--only NAME ...]

ATTEMPTS.json lists ``dict(name, recording, late, motion, plans=None, success=None)``: ``recording`` and ``late`` as the
attempt's start was prepared, ``motion`` the npz an episode server wrote with ``keep_motion``, ``plans`` an npz with the
policy's whole plans. The attempt is run again target by target, which must give the same joints as then. At each
decision the engine's state is kept, and so101.grasp_continuation goes on from there until something works or
nothing is left to try. The recorder's own check judges it. Without ``plans`` a decision is taken every 15 camera frames,
and what the arm was told next stands for the plan. Without ``motion`` too there is one decision, at the start; the
recording's own next targets, shifted as the start is, stand for the plan (see shifted_starts.py).

OUT gets ``NAME.json``, one row a decision, and ``NAME.npz`` with each decision's correction: the 50 targets the
policy planned (``policy_K``) and what comes of them if all are carried out (``policy_joints_K`` and so on), the planner's targets at 30 Hz from the same moment to the end of its hold (``planner_K``),
and what the recorder saw meanwhile. Only corrections that worked are kept. Existing files are skipped. Only training
piles are accepted. DATA is only read.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101 import moments
from so101.correction_selection import worth_asking
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick
from so101.trajectory_data import load_trajectory, save_trajectory

ROWS, EVERY = 50, 15  # Targets in a plan, and camera frames between decisions.
PATIENT_S, TRY_S = 600., 300.  # Physics seconds for an attempt itself, and for one way tried. Most need 5, in dense piles often more than 60, and a hand that jams the pile far more.
OTHER_BUILD = 2e-4  # Radians. An attempt played in another engine build goes on this closely in ours for the half second after a kept state; measured from 0.6.24 to 0.6.23: up to 1e-5.


class Moment(PreparedStart):
    """An episode's state in the middle, from which others can begin."""

    def __init__(self, trial):
        self.state = trial.demo.world.save()
        self.trial = self.copy(trial)

    @staticmethod
    def copy(trial):
        holder = object.__new__(PreparedStart)
        holder.trial = trial

        class Nowhere:  # ``begin`` puts the state into a world; here only what the recorder knows is copied.
            reset = configure_impulse_ledger = staticmethod(lambda *_: None)
        holder.state = None
        copied = holder.begin(Nowhere)
        copied.demo.world = copied.demo.recorder.world = None
        return copied


def at_frames(targets, first, rows=None):
    """Targets as a policy gives them: the one for the tick that begins now, then one for each coming camera frame.

    ``targets[i]`` is what tick ``i`` was told. The last one stays.
    """
    frame = next(k for k in range(first + 1) if next_frame_tick(k) >= first)
    ticks = [first]
    while len(ticks) < (rows or 10 ** 6):
        ticks.append(next_frame_tick(frame + len(ticks)))
        if rows is None and ticks[-1] >= len(targets):
            ticks.pop()
            break
    return np.asarray(targets)[np.minimum(np.array(ticks), len(targets) - 1)]


def decisions(motion, plans, first):
    """``[(tick, 50 targets)]`` of an attempt whose own part begins at tick ``first``."""
    told = motion['requested_joint_targets_rad']
    if plans is not None:
        return [(round(float(t) / DT), np.asarray(plan, float)) for t, plan in zip(plans['time_s'], plans['plan_rad'])]
    frames = [i for i in range(10 ** 4) if first <= next_frame_tick(i) < len(told)]
    return [(next_frame_tick(i), at_frames(told, next_frame_tick(i), ROWS)) for i in frames[::EVERY]]


def advance(trial, motion, tick):
    """Repeat the attempt's own targets up to ``tick``. Returns the largest difference of a joint, which should be 0."""
    recorder = trial.demo.recorder
    for now in range(len(recorder.requested), tick):
        trial._tick(motion['requested_joint_targets_rad'][now])
    return float(np.abs(np.asarray(recorder.q[-1]) - motion['tick_joint_positions_rad'][tick]).max())


def at_decision(folder, attempt, arm, tick, motion, replay):
    """An attempt's episode at one of its decisions, to go on from there: from a state its player kept, or else ``replay()``, an episode at some earlier tick, repeated up to this one.

    A kept state holds no contact forces, so nothing tells there whether the jaws hold a piece. That is why the one before is taken, and the attempt's own targets are repeated for the
    half second in between. The joints must be the attempt's own, bit for bit, or within ``OTHER_BUILD`` if another engine build played it. ``replay`` is called only if it is needed, as for the first decision. The result's ``begun_from`` says which
    it was: 'kept state', a fresh episode each time ('kept state, other build' if not bit for bit), or 'repeated', the very one that ``replay`` gave.
    """
    path = Path(folder) / 'states' / f'{attempt}.states'
    try:
        before = [kept for kept in moments.ticks(path) if kept < tick] if path.exists() else []
        if before:
            trial = Slot().begin(moments.load(path, arm, max(before)))
            if np.array_equal(np.asarray(trial.demo.recorder.q[-1], float), motion['tick_joint_positions_rad'][max(before)]) and (off := advance(trial, motion, tick)) <= OTHER_BUILD:
                trial.begun_from = 'kept state' if off == 0 else 'kept state, other build'
                return trial
            print(f'{attempt}: the state kept at tick {max(before)} does not lead to tick {tick} of the attempt; it is repeated instead', flush=True)
    except Exception as error:  # A damaged file costs time, not the attempt.
        print(f'{attempt}: its kept states cannot be used, it is repeated instead: {type(error).__name__}: {error}', flush=True)
    trial = replay()
    if off := advance(trial, motion, tick):
        raise RuntimeError(f'the attempt does not repeat: {off} rad at tick {tick}')
    trial.begun_from = 'repeated'
    return trial


def carried_out(trial, policy):
    """What the arm and the pieces really do if the policy's whole plan is carried out from here: one row for each target.

    Ends early if the piece is held for long enough; the last row then stays."""
    trial.last_tick, seen = 10 ** 9, len(trial.demo.recorder.observations) - 1
    trial.run(policy)
    rows = trial.demo.recorder.observations[seen:seen + ROWS]
    rows += rows[-1:] * (ROWS - len(rows))
    return tuple(np.asarray(values, float) for values in list(zip(*rows))[2:])


def apart(arm, policy, theirs, ours, grasp):
    """How far apart the hands are, both carried out: at the same time, and between where the policy is in half a second and the planner's whole way.

    ``theirs`` and ``ours`` are joints, one row a camera frame. ``aim`` compares where the policy heads with the grasp that worked."""
    ours = ours[np.minimum(np.arange(ROWS), len(ours) - 1)]
    rows = continuation.gaps(arm, theirs, ours)
    toward = continuation.aim(arm, policy)
    report = {f'{key}_{name}': float(values[row]) for key, values in rows.items() for name, row in (('half_second', EVERY), ('end', ROWS - 1))}
    ends = arm.site(theirs[EVERY])[:3]
    path = np.array([arm.site(q)[:3] for q in ours])
    report['off_way_mm'] = float(np.linalg.norm(path - ends, axis=1).min() * 1e3)
    if grasp is not None:
        report.update(aim_mm=float(np.linalg.norm(toward[:3] - grasp[:3]) * 1e3), aim_deg=float(np.degrees(continuation.turn_between(toward[3:], np.asarray(grasp[3:])))))
    return report


def keep_correction(args, attempt, trajectory, row, going, policy, first, target=None, more=()):
    """Save the whole episode as a recording: the start's prefix, the policy's own part, and from ``decision_tick`` on the planner's.

    Only what follows that tick is the planner's motion, so nothing before it may ever be a training target.
    ``target`` is another piece than the attempt's; ``more`` are further fields of the ``correction`` entry.
    """
    recorder, last = going.recorder, row['tries'][-1]
    channels, name = recorder.channels(), f"{attempt['name']}-{row['decision']}" + (f'-t{target}' if target is not None else '')
    digest = hashlib.sha256((f"{attempt['name']} {row['decision']}" + (f' {target}' if target is not None else '')).encode())  # Two attempts may share their first decision.
    for channel in sorted(channels):
        digest.update(channel.encode() + np.ascontiguousarray(channels[channel]).tobytes())
    checksum, old = digest.hexdigest(), trajectory.doc
    tick = row['tick']
    if tick not in np.rint(channels['time_s'] / DT).astype(int):
        raise RuntimeError('the decision is not at a camera frame')
    changed = {}
    if target is not None:
        x, y = going.demo.scene.centre(target)[:2]
        changed = dict(command=dict(phrase='grasp', target_index=target, goal_xy=None),
                       placement=dict(target_azimuth_rad=float(math.atan2(y, x)), target_radius_m=float(math.hypot(x, y)), pile_turn_rad=(old['placement'] or {}).get('pile_turn_rad'), pieces_above=None))
    doc = dict(
        trajectory_id='traj_' + checksum[:20], recording_id=f"{old['pile_id']}-correction-{name}-{checksum[:8]}", recording_sha256=checksum,
        source='scripts/planner_takeover.py', **dict({key: old[key] for key in ('pile_id', 'pile_sha256', 'robot_sha256', 'seed', 'command', 'static_boxes', 'placement')}, **changed),
        target_boxes=None, control_dt_s=DT, success=True, sft_exclusion=None, prefix_ticks=None, prefix_sha256=None,
        engine=dict(version=sys.modules['legophys'].__version__, commit=demo_recorder.ENGINES[ENGINE_SHA256]['commit'], native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS),
        outcome={key: last[key] for key in ('slip_mm', 'supported_ticks', 'rise_mm', 'grip_share', 'drift_mm', 'camera_overlap_mm') if key in last},
        correction=dict(dict(attempt=attempt['name'], decision=row['decision'], decision_tick=tick, policy_from_tick=first, recording=attempt['recording'], late=attempt['late'],
                             weights=attempt.get('weights'), kind=row['kind'], tries=row['tries'], policy_plan_rad=policy.tolist(), state_repeats=bool(attempt.get('motion'))), **dict(more)))
    shutil.rmtree(args.corrections / 'trajectories' / doc['pile_id'] / doc['trajectory_id'], ignore_errors=True)  # An interrupted run may have left the same motion with another list of tries.
    return str(save_trajectory(args.corrections / 'trajectories', doc, channels, piles=args.data / 'piles'))


def earlier_result(folder, name):
    """``{decision: (row, arrays)}`` of an earlier run that stay as they are: what worked, unless the hand was stuck or backed up without trying less."""
    if folder is None or not (folder / f'{name}.json').exists():
        return {}
    rows = json.loads((folder / f'{name}.json').read_text())['decisions']
    stay = {row['decision']: (row, {}) for row in rows if row['success'] and (row['kind'] != 'back up' or 'back_up_mm' in row['tries'][-1])}
    with np.load(folder / f'{name}.npz', allow_pickle=False) as file:
        for key in file.files:
            number = int(key.rpartition('_')[2])
            if number in stay:
                stay[number][1][key] = file[key]
    return stay


def study(args, arm, attempt):
    trajectory = load_trajectory(args.data / 'trajectories' / attempt['recording'])
    names, hashes = reserved_piles(args.data)
    if trajectory.doc['pile_id'] in names or trajectory.doc['pile_sha256'] in hashes:
        raise ValueError('not a training pile')
    start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    first, slot, motion, plans = start.late['tick'], Slot(), None, None
    if attempt.get('motion'):
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        if attempt.get('plans'):
            with np.load(attempt['plans'], allow_pickle=False) as file:
                plans = {key: file[key] for key in ('time_s', 'plan_rad')}
        taken = decisions(motion, plans, first)
    else:
        taken = [(first, at_frames(trajectory['requested_joint_targets_rad'], first, ROWS) + start.late['joint_offset'])]
    trial, rows, kept = Slot().begin(start), [], {}
    began, before, checked = np.asarray(trial.demo.pose[:3]), earlier_result(args.redo, attempt['name']), False
    wanted = range(len(taken))
    if args.per_attempt and motion:
        wanted = worth_asking([arm.site(motion['tick_joint_positions_rad'][tick]) for tick, _ in taken], began, args.per_attempt)
    for number, (tick, policy) in enumerate(taken):
        if number > max(wanted, default=-1):
            break
        demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        off, clock = advance(trial, motion, tick) if motion else 0., time.time()
        if off:
            raise RuntimeError(f'the attempt does not repeat: {off} rad at tick {tick}')
        if number < args.first_decision or number not in wanted:
            continue
        if number in before and (before[number][0]['kind'] == 'carry on' or not continuation.is_stuck(trial.demo.recorder, arm)):
            rows.append(before[number][0])
            kept.update(before[number][1])
            continue
        policy = np.clip(policy, trial.limits[:, 0], trial.limits[:, 1])
        moment, toward = Moment(trial), continuation.aim(arm, policy)
        if number and motion and not checked:  # A kept state must go on exactly as the attempt did.
            again, checked = slot.begin(moment), True
            if advance(again, motion, min(tick + 200, len(motion['requested_joint_targets_rad']))):
                raise RuntimeError('a kept state does not repeat the attempt')
        recorder = trial.demo.recorder
        row = dict(name=attempt['name'], decision=number, tick=tick, time_s=(tick - first) * DT, toward=toward.tolist(), jaw=float(recorder.request[5]),
                   moved_mm=float(np.linalg.norm(trial.demo.pose[:3] - began) * 1e3), touched_before=bool(recorder.touched_piece), stuck=continuation.is_stuck(recorder, arm), tries=[])
        closed = tick > first and continuation.shut(np.asarray(recorder.requested[first:], float)) is not None
        if args.before_contact and (closed or recorder.touched_piece or continuation.arm_touches(recorder.world)):
            break
        pressed, shut = continuation.both_jaws_press(recorder), continuation.shut(policy[:EVERY + 1]) is not None
        demo_recorder.ATTEMPT_LIMIT = args.try_seconds
        make = continuation.Early if args.early and not shut else continuation.Continuation  # A hand about to close is there already.
        for report, going in continuation.corrections(lambda: slot.begin(moment), toward, args.tries, pressed, shut, args.most, make):
            row['tries'].append(report)
            row.update(touches=len(going.touches), touches_target=trial.demo.target in going.touches, pressed=going.pressed)
        demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        last = row['tries'][-1]
        row.update(success=last['success'], kind=last['kind'], why=last['why'], seconds=time.time() - clock,
                   stage='holding' if pressed else 'in contact' if row['touches'] else 'after a miss' if row['touched_before'] or closed else 'before contact')
        kept[f'policy_{number}'] = policy
        theirs, links, bodies = carried_out(slot.begin(moment), policy)
        site = lambda joints: np.array([arm.site(q)[:3] for q in joints])
        kept.update({f'policy_joints_{number}': theirs, f'policy_site_{number}': site(theirs), f'policy_arm_poses_{number}': links.astype(np.float32),
                     f'policy_body_poses_{number}': bodies.astype(np.float32)})
        if row['success']:
            done = going.recorder
            ours = at_frames(done.requested, tick)
            times, phases, joints, links, bodies = zip(*done.observations[going.seen - 1:])
            row.update(apart(arm, policy, theirs, np.asarray(joints), last.get('grasp')))
            kept.update({f'planner_{number}': ours, f'time_s_{number}': np.asarray(times), f'phase_{number}': np.asarray(phases), f'joints_{number}': np.asarray(joints),
                         f'site_{number}': site(joints), f'arm_poses_{number}': np.asarray(links, np.float32), f'body_poses_{number}': np.asarray(bodies, np.float32),
                         f'applied_before_{number}': np.asarray(done.applied[tick - 1])})
            if args.corrections:
                row['saved'] = keep_correction(args, attempt, trajectory, row, going, policy, first)
        rows.append(row)
    return rows, kept


def read_attempts(path):
    """The list to study: a JSON file as described above, or the folder of a collection with ``attempts.jsonl``, ``motion`` and ``decisions``."""
    if not path.is_dir():
        return json.loads(path.read_text())
    rows = [row for row in map(json.loads, (path / 'attempts.jsonl').read_text().splitlines()) if row.get('command', 'grasp') == 'grasp']  # The corrector only grasps.
    round_name = '' if path.name == 'attempts' else path.name.removeprefix('attempts-') + '-'  # Every round counts its attempts from p000a.
    return [dict(name=round_name + row['attempt'], recording=row['trajectory'], late=row['late'], motion=str(path / 'motion' / f"{row['attempt']}.npz"), plans=str(path / 'decisions' / f"{row['attempt']}.npz"),
                 success=row['success'], weights=row['weights'], start_kind=row['kind'], beside_mm=row.get('beside_mm'), label=(row.get('training_label') or {}).get('label'), furthest=row['outcome']['furthest'])
            for row in rows if row['motion']]


def check(job):
    args, attempt = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        rows, kept = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), attempt)
        partial = args.out / f".{attempt['name']}.partial.npz"
        np.savez_compressed(partial, **kept)
        partial.rename(args.out / f"{attempt['name']}.npz")
        (args.out / f"{attempt['name']}.json").write_text(json.dumps(dict(attempt=attempt, decisions=rows)))
        return attempt['name'], ' '.join(dict([('carry on', 'c'), ('straight', 's'), ('small move', 'm'), ('back up', 'b'), ('as recorded', 'r')])[row['kind']] if row['success'] else '-' for row in rows)
    except Exception as error:
        return attempt['name'], f'{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--tries', type=int, default=4, help='different grasps to try in each way')
    parser.add_argument('--try-seconds', type=float, default=TRY_S, help='physics seconds after which a way counts as failed')
    parser.add_argument('--most', type=float, default=math.inf, help='ways to try at one decision altogether')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--first-decision', type=int, default=0, help='leave out earlier ones')
    parser.add_argument('--per-attempt', type=int, help='only this many decisions of each attempt, those with the hand low beside the piece first (see so101.correction_selection)')
    parser.add_argument('--redo', type=Path, help='an earlier OUT: only decisions that failed there or needed the hand to back up are tried again, the others are taken over')
    parser.add_argument('--before-contact', action='store_true', help='stop at the first touch or closing of an attempt')
    parser.add_argument('--early', action='store_true', help='hands that still move get going at once too (grasp_continuation.Early)')
    parser.add_argument('--corrections', type=Path, help='also save each correction that worked as a whole recording under this folder')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args, [row for row in read_attempts(args.attempts) if not args.only or row['name'] in args.only])


def run(args, attempts):
    """Study all that have no result in ``args.out`` yet, and print a line for each."""
    attempts = [row for row in attempts if not (args.out / f"{row['name']}.json").exists()]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words in pool.imap_unordered(check, [(args, attempt) for attempt in attempts], chunksize=1):
            print(name, words, flush=True)


if __name__ == '__main__':
    sys.exit(main())
