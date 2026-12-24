"""Planner corrections for all commands from states in the middle of recordings: the same state, many commands, targets and goals.

usage: continue_commands.py DATA OUT [--states 100] [--seed 1] [--processes 8] [--commands view place push grasp] [--own-only]

Each state is one random moment of one successful training recording, most with the hand shifted 5 to 40 mm. The piles take
turns. From exactly that state so101.command_continuation goes on with the recording's own command and with others: another
piece, another goal, another command. What the recorder's own check accepts is saved as a correction (see
docs/PLANNER_CORRECTIONS.md) in OUT/trajectories; all variants of a state share ``correction.same_state.id``. OUT/states
has a file for each state with everything tried, so a run can be continued. DATA is only read.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from planner_takeover import Moment, at_frames
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import Slot
from so101.grasp_continuation import aim, arm_touches, both_jaws_press, move_hand, shut
from so101.policy_trial import PolicyTrial
from so101.trajectory_data import BOX_GOAL, load_trajectory, save_trajectory

COMMANDS = ('view', 'place', 'push', 'grasp')
SHIFTED, SHIFT_MM, UP_MM = .75, (5., 40.), (-10., 20.)  # Share of states with the hand shifted, how far sideways, and how far up.
LEAST_PIXELS = 600  # Of another target in the wrist image, so that there is something to tell the targets apart by.
NEAR = .04  # Metres from hand to piece.
BLEND = 250  # Ticks over which PolicyTrial shifts the hand.


def moment_of(recording, tick):
    """``late`` for PolicyTrial at this observation tick."""
    phases = recording['tick_phase']
    begins = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1]])
    begin = begins[begins <= tick][-1]
    phase = str(phases[tick])
    return dict(phase=phase, offset_s=float((tick - begin) * DT), occurrence=int((phases[begins[begins < begin]] == phase).sum()))


def draw_states(data, count, seed, commands):
    """``(recording, seed)`` of the states: every round goes through all training piles in a new order, the commands take turns."""
    names, hashes = reserved_piles(data)
    rng, piles = np.random.default_rng(seed), {}
    for path in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        if path.parents[1].name in names:
            continue
        doc = json.loads(path.read_bytes())
        if doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['pile_sha256'] not in hashes and doc['command']['phrase'] in commands and doc['robot_sha256'] == ROBOT[6:70]:
            piles.setdefault(doc['pile_id'], {}).setdefault(doc['command']['phrase'], []).append(f'{doc["pile_id"]}/{doc["trajectory_id"]}')
    found, used, order = [], set(), []
    while len(found) < count:
        order = order or [sorted(piles)[i] for i in rng.permutation(len(piles))]
        own = piles[order.pop()]
        wanted = commands[len(found) % len(commands)]
        options = [name for name in own.get(wanted) or sum(own.values(), []) if name not in used] or sum(own.values(), [])
        name = options[rng.integers(len(options))]
        used.add(name)
        found.append((name, int(rng.integers(2 ** 31))))
    return found


def stand(arm, recording, rng):
    """An episode at a random moment of the recording, perhaps with the hand shifted. Returns it with ``late`` and the shift in millimetres."""
    ticks, phases = recording.observation_ticks, recording['tick_phase']
    settled = int(np.flatnonzero(phases != 'settle')[0])
    done = np.flatnonzero(np.isin(phases, ('rest', 'hold')))
    ends = int(done[0]) if len(done) else len(phases)
    shifted = rng.random() < SHIFTED
    usable = ticks[(ticks > max(settled, 300) + (BLEND if shifted else 0)) & (ticks < ends - 50)]
    for _ in range(20):
        tick = int(rng.choice(usable))
        late, shift = moment_of(recording, tick), 0.
        if shifted:
            angle, shift = rng.uniform(0, 2 * math.pi), rng.uniform(*SHIFT_MM)
            joints = recording['requested_joint_targets_rad'][tick - 1]
            moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, rng.uniform(*UP_MM)]) / 1e3)
            if moved is None:
                continue
            late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
        return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift
    raise ValueError('no moment from which the hand can be shifted')


def variants(own, scene, pixels, holding, commands, rng):
    """``[(command, target, goal, how it differs)]`` for one state, the recording's own first."""
    command, target, goal = own
    found = [(*own, 'own')] if command in commands else []
    if holding:  # Whatever the jaws hold stays the target; only the goal may change.
        if 'place' in commands:
            found += [('place', target, there, 'other goal' if command == 'place' else 'other command') for there in continuation.places_free(scene, target, 'place', rng, 3)]
        if command != 'grasp' and 'grasp' in commands:
            found.append(('grasp', target, None, 'other command'))
        return found
    for name in commands:
        wanted, order = 3 if name == command else 2, [i for i in planner.target_order(scene.clouds, name, rng) if pixels[i] >= LEAST_PIXELS]
        if name == command and name in ('place', 'push'):
            found += [(name, target, there, 'other goal') for there in continuation.places_free(scene, target, name, rng, 2)]
        for piece in order:
            if wanted == 0:
                break
            if name == command and piece == target or name == 'push' and planner.covered(scene, piece):
                continue
            goals = continuation.places_free(scene, piece, name, rng, 1) if name in ('place', 'push') else [None]
            if goals:
                wanted -= 1
                found.append((name, piece, goals[0], 'other target' if name == command else 'other command'))
    return found


def keep(args, recording, going, row, state):
    """Save the whole episode, the recording's part and then the planner's, as a correction."""
    recorder, old = going.recorder, recording.doc
    channels = recorder.channels()
    digest = hashlib.sha256(f"{state['id']} {row['variant']}".encode())
    for name in sorted(channels):
        digest.update(name.encode() + np.ascontiguousarray(channels[name]).tobytes())
    checksum, tick, last = digest.hexdigest(), state['tick'], row['tries'][-1]
    if tick not in np.rint(channels['time_s'] / DT).astype(int):
        raise RuntimeError('the decision is not at a camera frame')
    placement = dict(old['placement'] or {}, target_azimuth_rad=row['azimuth_rad'], target_radius_m=row['reach_m'])
    doc = dict(
        trajectory_id='traj_' + checksum[:20], recording_id=f"{old['pile_id']}-correction-{state['id']}-{row['variant']}-{checksum[:8]}", recording_sha256=checksum,
        source='scripts/continue_commands.py', **{key: old[key] for key in ('pile_id', 'pile_sha256', 'robot_sha256', 'seed', 'static_boxes')}, placement=placement,
        command=dict(phrase=row['command'], target_index=row['target'], goal_xy=row['goal'], **(BOX_GOAL if row['command'] == 'place' else {})),
        target_boxes=None, control_dt_s=DT, success=True, sft_exclusion=None, prefix_ticks=None, prefix_sha256=None,
        engine=dict(version=sys.modules['legophys'].__version__, commit=demo_recorder.ENGINES[ENGINE_SHA256]['commit'], native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS),
        outcome={key: value for key, value in last.items() if key.endswith(('_mm', '_ticks', '_share', '_pixels', '_centre', '_deg')) or key in ('strokes', 'lifts', 'ends')},
        correction=dict(attempt=state['id'], decision=row['variant'], decision_tick=tick, policy_from_tick=tick, recording=state['recording'], late=state['late'], weights=dict(name='recording'),
                        source_state='recording', kind=last['kind'], tries=row['tries'], state_repeats=True, moment=row['moment'], stage=row['stage'], differs=row['differs'], shift_mm=state['shift_mm'],
                        same_state=dict(id=state['id'], original_target=state['own'][1], original_command=state['own'][0], original_goal=state['own'][2], target_pixels=row['target_pixels'])))
    return str(save_trajectory(args.out / 'trajectories', doc, channels, piles=args.data / 'piles'))


def study(args, arm, name, seed):
    rng, recording = np.random.default_rng(seed), load_trajectory(args.data / 'trajectories' / name)
    trial, late, shift = stand(arm, recording, rng)
    demo, recorder = trial.demo, trial.demo.recorder
    command, tick = recording.command, len(recorder.requested)
    own = command['phrase'], command['target_index'], None if command['goal_xy'] is None else [float(v) for v in command['goal_xy']]
    state = dict(id=f"{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} {late}'.encode()).hexdigest()[:10]}", recording=name, late=late, tick=tick, shift_mm=shift, own=own, seed=seed)
    links, resting = recorder.carriers()
    pressed, lifted = both_jaws_press(recorder), bool(links) and resting < .1
    moment, slot = Moment(trial), Slot()
    ahead = at_frames(recording['requested_joint_targets_rad'], tick, 50) + np.asarray(late.get('joint_offset', np.zeros(6)))
    again = slot.begin(moment)
    for _ in range(100):  # A kept state must go on exactly as the episode does.
        trial._tick(recorder.request)
        again._tick(again.demo.recorder.request)
    if not np.array_equal(recorder.q[-1], again.demo.recorder.q[-1]) or not np.array_equal(demo.world.poses(), again.demo.world.poses()):
        raise RuntimeError('a kept state does not repeat the episode')
    now = continuation.start_command(slot.begin(moment), *own, True).demo
    scene, joints = now.scene, np.asarray(now.world.joints(), float)
    hand, touched = arm.site(joints)[:3], arm_touches(now.world)
    pixels = planner.WristViewAside(arm, scene).all_pixels(joints, scene.poses)
    state.update(pressed=pressed, lifted=lifted, touches=touched, hand=hand.tolist(), joints=joints.tolist(), rows=[])
    listed = [(*own, 'own')] if args.own_only else variants(own, scene, pixels, pressed or lifted, args.commands, rng)
    for number, (phrase, target, goal, differs) in enumerate(listed):
        began, centre = time.time(), scene.centre(target)
        mine = target == own[1]
        gap = float(np.linalg.norm(scene.clouds[target] - hand, axis=1).min())
        stage = 'holding' if mine and lifted else 'gripped' if mine and pressed else 'touching' if target in touched else 'touching others' if touched else 'near' if gap < NEAR else 'on the way'
        row = dict(variant=number, command=phrase, target=target, goal=goal, differs=differs, stage=stage, moment='early' if stage == 'on the way' else 'late', target_pixels=int(pixels[target]),
                   reach_m=float(np.hypot(*centre[:2])), azimuth_rad=math.atan2(centre[1], centre[0]), tries=[])
        begin = lambda: continuation.start_command(slot.begin(moment), phrase, target, goal, differs == 'own')
        toward = aim(arm, ahead) if differs == 'own' and phrase in ('grasp', 'place') else None
        going = None
        for report, going in continuation.goings(phrase, begin, pressed=mine and pressed, lifted=mine and lifted, closing=mine and shut(ahead[:16]) is not None, toward=toward):
            row['tries'].append(report)
        last = row['tries'][-1] if row['tries'] else dict(success=False, no_plan=True, why='no plan: nothing to try', kind=None)
        row.update(success=last['success'], kind=last['kind'], why=last['why'], seconds=time.time() - began)
        if row['success']:
            row.update(seconds_long=(len(going.recorder.requested) - tick) * DT, saved=keep(args, recording, going, row, state))
        state['rows'].append(row)
    return state


def work(job):
    args, name, seed = job
    path = args.out / 'states' / f"{name.replace('/', '-')}-{seed}.json"
    if path.exists():
        return name, 'done before'
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 240.
        demo_recorder.engine(wheels=args.data / 'engine')
        began = time.time()
        state = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), name, seed)
        state['seconds'] = time.time() - began
        words = ' '.join(f"{row['command']}:{row['kind'] if row['success'] else '-' if row['tries'] and not row['tries'][-1].get('no_plan') else 'x'}" for row in state['rows'])
    except Exception as error:
        state = dict(recording=name, seed=seed, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1500:])
        words = state['error']
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(state))
    partial.rename(path)
    return name, words


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--states', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--commands', nargs='+', choices=COMMANDS, default=list(COMMANDS))
    parser.add_argument('--from-commands', nargs='+', choices=COMMANDS, default=list(COMMANDS), help='recordings to take states from')
    parser.add_argument('--own-only', action='store_true', help='only go on with the recording\'s own command')
    args = parser.parse_args()
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot'):  # Readers look for them beside the recordings.
        if not (args.out / name).exists():
            (args.out / name).symlink_to(os.path.relpath(args.data / name, args.out))
    jobs = [(args, *state) for state in draw_states(args.data, args.states, args.seed, args.from_commands)]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=6) as pool:
        for name, words in pool.imap_unordered(work, jobs, chunksize=1):
            print(time.strftime('%H:%M:%S'), name, words, flush=True)


if __name__ == '__main__':
    sys.exit(main())
