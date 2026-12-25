"""Two verdicts on the same grasp attempts: the official check, and one that also believes the jaws' forces. Nothing official is changed.

usage: success_check.py DATA OUT.json KIND SOURCE ... [--processes 15] [--root SHARED] [--evaluation]
KIND ``attempts``: folders of a policy's attempts. ``steps``: folders of planner_in_steps.py --keep-motion.

``PolicyTrial`` wants a jaw in the list of overlapping pieces at every camera frame of 1.4 s. A piece held still may keep a hair of
clearance, is then in no list although both jaws press on it, and the 1.4 s begin again. The second verdict accepts either the list
or a normal force from both jaws at that frame. Everything else is the same: 1 cm up, slip under 2 mm, no support by anything that
was not lifted, and at the end the recorder's own ``grasp_result``, by which each jaw presses in at least half of all ticks.

Each attempt is repeated exactly. Where the second verdict accepts, everything is repeated once more up to that moment and the last order
is kept for ``LONGER`` seconds: a piece really held is then still up, has not slipped, and both jaws press.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.arm_planner import FINGERS
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256, HELD_SHARE
from so101.episodes import PreparedStart, Slot
from so101.other_targets import retarget
from so101.policy_trial import HOLD_TICKS, LIFTED, next_frame_tick
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder

LONGER = 3.  # Seconds to go on holding.


class Second:
    """The second verdict, kept beside the official one. ``tick`` after every control tick, ``frame`` at every camera frame."""

    def __init__(self, demo):
        self.demo, self.opened, self.accepted, self.rows = demo, None, None, []

    def tick(self):
        demo, recorder = self.demo, self.demo.recorder
        contacts, _ = recorder._contacts()
        force = {link: 0. for link in FINGERS}
        for kind, body, _, normal in contacts:
            if kind == 'arm' and body in force:
                force[body] += float(np.linalg.norm(normal)) / DT
        links, resting = recorder.carriers()
        self.presses = set(FINGERS) <= links
        lift, held = float(demo.pose[2] - demo.start[2]), demo.in_hand()
        if self.opened is not None:
            self.held += 1
            for link in links:
                self.gripped[link] = self.gripped.get(link, 0) + 1
            self.supported += resting > .1
            self.least = min(self.least, lift)
        self.rows.append((lift, *held, *(force[link] for link in FINGERS), bool(recorder.touching), resting if np.isfinite(resting) else 9.))

    def frame(self):
        demo, now = self.demo, len(self.demo.recorder.requested)
        slip = np.linalg.norm(demo.in_hand() - self.before) if self.opened is not None else 0.
        lift = float(demo.pose[2] - demo.start[2])
        achieved = lift >= LIFTED and (bool(demo.recorder.touching) or self.presses) and slip <= .002 and not (self.opened is not None and self.supported)
        if not achieved:
            self.opened = None
        elif self.opened is None:
            self.opened, self.before, self.held, self.gripped, self.supported, self.least = now, demo.in_hand(), 0, {}, 0, np.inf
        elif now - self.opened >= HOLD_TICKS['grasp']:
            if self.least >= LIFTED and min(self.gripped.get(link, 0) for link in FINGERS) >= HELD_SHARE * self.held:
                self.accepted = now if self.accepted is None else self.accepted
            self.opened = None


def play(trial, orders, second, until=None):
    """Give the orders, with both verdicts at each camera frame. Returns the tick at which the official one was given, or None."""
    recorder, official = trial.demo.recorder, None
    trial.last_tick = 10 ** 9
    for tick in range(len(recorder.requested), len(orders) if until is None else until):
        frame = next_frame_tick(len(recorder.observations))
        trial._tick(orders[min(tick, len(orders) - 1)])
        second.tick()
        if len(recorder.requested) == frame:
            if official is None:
                trial._judge()
                official = len(recorder.requested) if trial.success else None
            second.frame()
    return official


def held_longer(trial, second):
    """Keep the last order for ``LONGER`` seconds more and say what became of the piece."""
    demo, before = trial.demo, trial.demo.in_hand()
    begun, order = len(second.rows), demo.recorder.request.copy()
    for _ in range(round(LONGER / DT)):
        trial._tick(order)
        second.tick()
    rows = np.array(second.rows[begun:], float)
    slip = np.linalg.norm(rows[:, 1:4] - before, axis=1) * 1e3
    return dict(least_lift_mm=float(rows[:, 0].min() * 1e3), slip_mm=float(slip.max()), both_press_share=float(((rows[:, 4] > 0) & (rows[:, 5] > 0)).mean()), list_empty_share=float(1 - rows[:, 6].mean()),
                stays=bool(rows[:, 0].min() >= LIFTED and slip.max() <= 2 and rows[-1, 4] > 0 and rows[-1, 5] > 0))


def compare(args, arm, item):
    trajectory = load_trajectory(recording_folder(argparse.Namespace(data=args.data, sets=args.root / 'corrections'), item['recording']), piles=args.data / 'piles', robots=args.data / 'robot')
    if trajectory.command['phrase'] != 'grasp':
        trajectory.command = dict(phrase='grasp', target_index=trajectory.command['target_index'], goal_xy=None)
    start = PreparedStart(arm, trajectory, item['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    with np.load(item['motion'], allow_pickle=False) as file:
        orders, joints = file['requested_joint_targets_rad'], file['tick_joint_positions_rad']

    def stand():
        trial = Slot().begin(start)
        if item.get('target') is not None and item['target'] != trial.demo.target:
            retarget(trial, item['target'])
        return trial
    trial = stand()
    second = Second(trial.demo)
    official = play(trial, orders, second)
    ticks = len(trial.demo.recorder.q)
    if np.abs(np.asarray(trial.demo.recorder.q) - joints[:ticks]).max():
        raise RuntimeError('the attempt does not repeat')
    rows, first = np.array(second.rows, float), start.late['tick']
    result = dict(name=item['name'], source=item['source'], recorded_success=item.get('success'), official=None if official is None else (official - first) * DT, second=None if second.accepted is None else (second.accepted - first) * DT,
                  most_lift_mm=float(rows[:, 0].max() * 1e3), seconds_up=float((rows[:, 0] >= LIFTED).sum() * DT), list_empty_while_pressed=float(((rows[:, 0] >= LIFTED) & (rows[:, 4] > 0) & (rows[:, 5] > 0) & (rows[:, 6] == 0)).sum() * DT))
    for name, at in (('second', second.accepted), ('official', official)):
        if at is not None:
            again = stand()
            watch = Second(again.demo)
            play(again, orders, watch, at)
            result[f'{name}_held_longer'] = held_longer(again, watch)
            if not result[f'{name}_held_longer']['stays'] or name == 'second' and official is None:
                more = np.array(watch.rows, float)
                np.savez_compressed(args.out.parent / 'courses' / f"{item['source']}-{item['name']}-held-longer-after-{name}.npz", lift_m=more[:, 0], in_hand_m=more[:, 1:4], jaw_force_n=more[:, 4:6], in_list=more[:, 6], support_share=more[:, 7], first=first, held_from=at - first,
                                    orders=np.asarray(again.demo.recorder.requested[at - 250:at + 1], float))
    if (official is None) != (second.accepted is None) or rows[:, 0].max() >= LIFTED and official is None:
        np.savez_compressed(args.out.parent / 'courses' / f"{item['source']}-{item['name']}.npz", lift_m=rows[:, 0], in_hand_m=rows[:, 1:4], jaw_force_n=rows[:, 4:6], in_list=rows[:, 6], support_share=rows[:, 7], first=first)
    return result


def check(job):
    args, item = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        return compare(args, planner.Arm(str(args.data / 'robot' / ROBOT)), item)
    except Exception:
        return dict(name=item['name'], source=item['source'], error=traceback.format_exc()[-800:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('kind', choices=('attempts', 'steps'))
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--root', type=Path, default=Path('/mnt/data/lego-planner-takeover'))
    parser.add_argument('--processes', type=int, default=15)
    args = parser.parse_args()
    (args.out.parent / 'courses').mkdir(parents=True, exist_ok=True)
    items = []
    for source in args.sources:
        if args.kind == 'attempts':
            items += [dict(row, source=source.name) for row in read_attempts(source)]
            continue
        for path in sorted(source.glob('*.json')):
            row = json.loads(path.read_text())
            doc = json.loads((Path(row['folder']) / 'trajectory.json').read_text())
            items.append(dict(name=row['name'], source=source.name, recording=doc['correction']['recording'], late=doc['correction']['late'], target=doc['command']['target_index'], motion=str(path.with_suffix('.npz')), success=row['in_steps']['success']))
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=8) as pool:
        rows = []
        for row in pool.imap_unordered(check, [(args, item) for item in items]):
            rows.append(row)
            if 'error' in row or (row['official'] is None) != (row['second'] is None):
                print({key: value for key, value in row.items()}, flush=True)
    args.out.write_text(json.dumps(rows, indent=1))
    good = [row for row in rows if 'error' not in row]
    for source in sorted({row['source'] for row in rows}):
        some = [row for row in good if row['source'] == source]
        print(source, len(some), 'errors', sum(row['source'] == source for row in rows) - len(some), 'official', sum(row['official'] is not None for row in some), 'as recorded', sum((row['official'] is not None) == bool(row['recorded_success']) for row in some),
              'second', sum(row['second'] is not None for row in some), 'only second', sum(row['official'] is None and row['second'] is not None for row in some), 'only official', sum(row['official'] is not None and row['second'] is None for row in some),
              'second stays', sum(row.get('second_held_longer', {}).get('stays', False) for row in some), 'official stays', sum(row.get('official_held_longer', {}).get('stays', False) for row in some))


if __name__ == '__main__':
    main()
