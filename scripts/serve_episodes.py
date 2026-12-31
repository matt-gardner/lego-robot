"""Physics side of reinforcement learning: many short episodes from late moments of recordings, in several processes.

usage: serve_episodes.py DATA EXCHANGE --mode training|evaluation [--processes 8] [--slots 16] [--preparers 1]

The learner talks to it through the folder EXCHANGE with so101.episode_client. DATA is only read. Everything runs in
the current engine build. A start from a recording made in another build is kept only if the recording's targets still
succeed here, and what is sent is always this build's state, never the recorded one.

Mode ``training`` refuses piles reserved for validation or evaluation, now or later; mode ``evaluation`` takes only
those. Starts are prepared in processes of their own and passed on as files in a private folder, so preparing them
stalls no slot. A slot's request stays on disk until it is answered: if a process dies, its successor reports the
episode as lost and the slot is idle again.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episode_client import NAME
from so101.episodes import ArmPickler, ArmUnpickler, PreparedStart, Slot
from so101.exchange import load, receive, remove, send
from so101.moments import Moments
from so101.touches import Touches
from so101.trajectory_data import load_trajectory

POLL, HISTORY, MOST_RESTARTS = .003, 4, 200  # Runs last for days; a process that dies costs only the tries it held.
STATES_APART = round(2 / DT)  # Ticks between the states kept with ``--states``. Each takes about 1.2 MB; from the last one before a decision a planner repeats at most these two seconds.
KEPT_STARTS = 4  # In each process. A start takes about 10 MB in memory and 10 ms to load again.


class Refused(ValueError):
    """The request makes no sense or is not allowed; nothing broke."""


def check_pile(data, mode, trajectory):
    names, hashes = reserved_piles(data)
    pile, doc = trajectory.doc['pile_id'], trajectory.doc
    reserved = pile in names or doc['pile_sha256'] in hashes
    if mode == 'training' and reserved:
        raise Refused(f'{pile} is reserved for validation or evaluation')
    if mode == 'evaluation' and not reserved:
        raise Refused(f'{pile} is a training pile')
    if not doc['success'] or doc['sft_exclusion']:
        raise Refused('the recording failed or is excluded')


def kept_start(args, info):
    """Where this start lies in ``--cache``, whatever name the learner gives it; it is the same only with everything it was made from."""
    made_from = [info['trajectory'], info['late'], info.get('limit_s'), ROBOT, ENGINE_SHA256, ENGINE_SETTINGS]
    return args.cache / f'{hashlib.sha256(json.dumps(made_from, sort_keys=True, default=str).encode()).hexdigest()}.start'


def prepare(args, arm, store, info):
    """Runs in a process of its own: make one start, leave it in ``store``, then tell the learner."""
    name, began = info['add'], time.time()
    answer = dict(start=name)
    try:
        trajectory = load_trajectory(args.data / 'trajectories' / info['trajectory'])
        check_pile(args.data, args.mode, trajectory)
        if trajectory.doc['robot_sha256'] != arm.robot.sha256:
            raise Refused('the recording is of another robot model')
        kept = kept_start(args, info) if args.cache else None
        if kept is not None and kept.exists():
            with kept.open('rb') as file:
                start = ArmUnpickler(file, arm).load()
            os.link(kept, store / f'{name}.start')
        else:
            start = PreparedStart(arm, trajectory, info['late'], info.get('limit_s'), build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
            partial = store / f'.{name}.partial'
            with partial.open('wb') as file:
                ArmPickler(file, arm).dump(start)
            if kept is not None and not kept.exists():
                os.link(partial, kept)
            partial.rename(store / f'{name}.start')
        answer.update(ready=True, command=trajectory.command['phrase'], target=trajectory.command['target_index'], goal=trajectory.command['goal_xy'],
                      pile=trajectory.doc['pile_id'], pieces=len(trajectory.pile.part_bytes), late=start.late, own_build=start.trial.own_build,
                      limit_s=(start.trial.last_tick - start.late['tick']) * DT)
    except Exception as error:
        answer.update(refused=f'{type(error).__name__}: {error}')
    send(args.exchange, f'start-{name}', dict(answer, prepare_s=time.time() - began))


class Place:
    """One slot: its world and the episode running in it."""

    def __init__(self, number, touches=False, arm=None, folder=None):
        """With ``arm`` the state at every decision is noted, see ``so101.moments``; they wait on disk in ``folder``."""
        self.folder = folder
        self.number, self.slot, self.trial, self.episode, self.busy = number, Slot(), None, None, 0.
        self.note, self.touches = touches, None
        self.arm, self.moments = arm, None

    def begin(self, wanted, find):
        start = find(wanted['start'])
        self.trial = self.slot.begin(start)
        self.touches = Touches(self.trial.demo.recorder) if self.note else None
        self.moments = None if self.arm is None or not wanted['keep_motion'] else Moments(self.arm, start, self.folder, STATES_APART)
        self.episode, self.start, self.keep = wanted['episode'], wanted['start'], wanted['keep_motion']
        self.tick, self.began, self.busy = start.late['tick'], time.time(), 0.
        self.best, self.best_tick = None, self.tick

    def run(self, targets):
        targets = np.asarray(targets, float)
        if len(targets) > 50:
            raise Refused('at most 49 frames at a time')
        began = time.perf_counter()
        try:
            going = self.trial.run(targets)
        finally:
            self.busy += time.perf_counter() - began
        trial = self.trial
        closer = -trial.most_lift if trial.best_off_centre is None and trial.best_goal_error is None else trial.best_off_centre if trial.best_goal_error is None else trial.best_goal_error
        if self.best is None or closer < self.best - 1e-4:
            self.best, self.best_tick = closer, len(trial.demo.recorder.requested)
        return going

    def outcome(self):
        """The verdict, with ``tail_s``: simulated seconds since the attempt last came closer to its goal."""
        ticks = len(self.trial.demo.recorder.requested)
        return dict(self.trial.outcome(), episode=self.episode, start=self.start, episode_s=(ticks - self.tick) * DT, tail_s=(ticks - self.best_tick) * DT,
                    busy_s=self.busy, physics_s=self.trial.demo.recorder.spent, wall_s=time.time() - self.began, now=self.trial.now(), **(dict(touches=self.touches.told()) if self.touches else {}))


def answer(place, info, targets, find, motion):
    """Do what one request asks. Returns ``(info, arrays)`` for the learner."""
    reply, arrays, wanted = {}, {}, info.get('next')
    if (episode := info.get('episode')) is not None and episode != place.episode:
        reply['ended'], wanted = dict(episode=episode, error='it is not running here' + (f', but {place.episode!r} is' if place.episode else '; if it was, it is lost')), None
    elif episode is not None:
        try:
            if info.get('abandon'):
                place.trial.failure, place.trial.success, going = 'abandoned', False, False
            else:
                going = place.run(targets)
            if not going:
                reply['ended'] = place.outcome()
                arrays = {f'final_{key}': value[-1:] for key, value in place.trial.newest(1).items()}
                if place.keep:
                    if place.moments is not None and not reply['ended']['success']:  # First, so that whoever sees the motion finds the states too.
                        (motion.parent / 'states').mkdir(exist_ok=True)
                        place.moments.write(motion.parent / 'states' / f'{episode}.states')
                    motion.mkdir(exist_ok=True)
                    send(motion, episode, reply['ended'], **{key: np.asarray(value) for key, value in place.trial.demo.recorder.channels().items()})
                place.trial = place.episode = place.moments = None
        except Exception as error:  # Reported as an error, never as a policy failure. The world may be broken, so it goes too.
            reply.update(ended=dict(episode=episode, start=place.start, error=f'{type(error).__name__}: {error}'))
            traceback.print_exc()
            place.slot, place.trial, place.episode = Slot(), None, None
    elif place.episode is not None:
        reply['refused'], wanted = f'{place.episode!r} is still running', None
    if wanted and place.episode is None:
        try:
            place.begin(wanted, find)
        except Exception as error:
            reply['refused'] = f'{type(error).__name__}: {error}'
            place.slot, place.trial, place.episode = Slot(), None, None
    if place.episode is not None:
        reply.update(episode=place.episode, start=place.start, now=place.trial.now())
        seen = place.trial.newest(HISTORY)
        arrays.update({key: value if key in ('time_s', 'joints', 'previous_applied') else value[-1:] for key, value in seen.items()})
        # What a robot goes by to know whether it holds something, and where the piece last lay: every observation since the last answer.
        if place.trial.sent < len(place.trial.demo.recorder.observations):  # Nothing new after a refused request.
            since = place.trial.observe()
            arrays.update(since_joints=since['joints'], since_applied=since['previous_applied'], since_arm=since['arm_poses'], since_piece=since['body_poses'][:, place.trial.demo.target])
        if place.moments is not None:
            place.moments.keep(place.trial)
    return reply, arrays


def work(args, arm, store, numbers):
    """Runs in a process of its own: serve these slots until the parent is gone."""
    parent, places, starts = os.getppid(), [Place(number, args.touches, arm if args.states else None, store) for number in numbers], OrderedDict()

    def find(name):
        path = store / f'{name}.start'
        if not NAME.fullmatch(name) or not path.exists():
            starts.pop(name, None)
            raise Refused(f'there is no start {name!r}')
        stamp = path.stat().st_mtime_ns  # A dropped name may come back as another start.
        if name not in starts or starts[name][0] != stamp:
            with path.open('rb') as file:
                starts[name] = stamp, ArmUnpickler(file, arm).load()
        starts.move_to_end(name)
        while len(starts) > KEPT_STARTS:
            starts.popitem(last=False)
        return starts[name][1]

    def waiting(slot):
        """The number of the slot's latest request on disk, or None. A repeated delivery may have left an older one behind."""
        return max((int(path.stem.rsplit('-', 1)[1]) for path in args.exchange.glob(f'act-{slot}-*.npz')), default=None)

    asked = {place.number: waiting(place.number) for place in places}  # A successor continues where the numbering stands.
    while os.getppid() == parent:
        idle = True
        for place in places:
            number = asked[place.number]
            if number is None:
                number = asked[place.number] = waiting(place.number)
                if number is None:
                    continue
            path = args.exchange / f'act-{place.number}-{number}.npz'
            if not path.exists():
                continue
            idle, taken = False, time.time()
            try:
                queued = taken - path.stat().st_mtime
            except OSError:
                queued = 0.
            spent, (info, arrays) = place.busy, load(path)
            reply, arrays = answer(place, info, arrays.get('targets'), find, args.exchange / 'motion')
            # Where the time went: waiting for this process, stepping the physics, and handling altogether. The
            # rest of what the learner waits is the way through the folder.
            reply['server'] = dict(queued_s=queued, stepping_s=reply['ended'].get('busy_s', spent) - spent if 'ended' in reply else place.busy - (spent if 'episode' in info else 0.),
                                   handling_s=time.time() - taken)
            send(args.exchange, f'seen-{place.number}-{number}', reply, **arrays)
            remove(path)  # After the answer: if this process dies before it, its successor still finds the request.
            asked[place.number] = number + 1
            if 'ended' in reply:
                try:
                    with (args.exchange / f'episodes-{numbers[0]}.jsonl').open('a') as log:
                        log.write(json.dumps(reply['ended']) + '\n')
                except OSError as error:  # The learner has the outcome; a missing log line is no reason to lose the other slots.
                    print(f'not logged: {error}', flush=True)
        if idle:
            time.sleep(POLL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('exchange', type=Path)
    parser.add_argument('--mode', required=True, choices=('training', 'evaluation'))
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--slots', type=int, default=16)
    parser.add_argument('--preparers', type=int, default=1, help='starts prepared at the same time')
    parser.add_argument('--time-limit', type=float, default=600., help='physics seconds before an episode is given up, reported as an error')
    parser.add_argument('--idle-limit', type=float, default=7200., help='seconds without any message before the server ends')
    parser.add_argument('--touches', action='store_true', help='also tell what the arm touched and when, see so101.touches; the motion stays the same')
    parser.add_argument('--states', action='store_true', help='keep the state at a decision every two seconds of failed attempts whose motion is kept, in EXCHANGE/states, see so101.moments; the motion stays the same')
    parser.add_argument('--cache', type=Path, help='keep prepared starts here, on the disk of the temporary folder, for the next server')
    parser.add_argument('--wheels', type=Path, help='folder with the engine build; default DATA/engine')
    args = parser.parse_args()
    if list(args.exchange.glob('*')):
        raise SystemExit(f'{args.exchange} is not empty')
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = args.time_limit
    engine = demo_recorder.engine(wheels=args.wheels or args.data / 'engine')
    arm, context = planner.Arm(str(args.data / 'robot' / ROBOT)), multiprocessing.get_context('fork')
    arm.reaches([np.r_[arm.home[:5], arm.opened]])  # Whatever the engine sets up on first use; forks share it.
    shares = [list(range(args.slots))[i::args.processes] for i in range(min(args.processes, args.slots))]
    reason, restarts, preparing, queue, change, last = 'finished', 0, {}, [], 0, time.time()
    with tempfile.TemporaryDirectory(prefix='episodes-') as folder:
        store = Path(folder)

        def fork(target, *rest):
            child = context.Process(target=target, args=(args, arm, store, *rest), daemon=True)
            child.start()
            return child

        workers = [fork(work, share) for share in shares]
        send(args.exchange, 'ready', dict(slots=args.slots, processes=len(workers), mode=args.mode, engine=engine.__version__))
        try:
            while True:
                if (args.exchange / f'change-{change:08d}.npz').exists():
                    info, change, last = receive(args.exchange, f'change-{change:08d}')[0], change + 1, time.time()
                    if info.get('finish'):
                        break
                    if 'drop' in info:
                        queue = [row for row in queue if row['add'] != info['drop']]
                        if info['drop'] in preparing:
                            preparing.pop(info['drop']).terminate()
                        (store / f"{info['drop']}.start").unlink(missing_ok=True)
                    else:
                        queue.append(info)
                    continue
                for name, child in list(preparing.items()):
                    if not child.is_alive():
                        del preparing[name]
                        if child.exitcode:
                            send(args.exchange, f'start-{name}', dict(start=name, refused=f'preparing it ended with code {child.exitcode}'))
                while queue and len(preparing) < args.preparers:
                    info = queue.pop(0)
                    preparing[info['add']] = fork(prepare, info)
                for i, child in enumerate(workers):
                    if not child.is_alive():
                        restarts += 1
                        print(f'slots {shares[i]} ended with code {child.exitcode}, restart {restarts}', flush=True)
                        if restarts > MOST_RESTARTS:
                            raise RuntimeError('its processes keep dying')
                        workers[i] = fork(work, shares[i])
                try:
                    last = max([last, *(path.stat().st_mtime for path in args.exchange.glob('episodes-*.jsonl'))])
                except OSError:
                    pass  # The shared folder hesitated; look again in a moment.
                if time.time() - last > args.idle_limit:
                    reason = 'idle limit'
                    break
                time.sleep(.1)
        except BaseException as error:
            reason = f'{type(error).__name__}: {error}'
            raise
        finally:
            for child in (*workers, *preparing.values()):
                child.terminate()
            (args.exchange / 'STOPPED').write_text(reason)


if __name__ == '__main__':
    sys.exit(main())
