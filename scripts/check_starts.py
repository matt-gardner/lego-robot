"""Do late starts made from recordings still hold in another physics engine? Plays each recording up to its start in ONE engine
build and then its own targets to the end, as the episode server does when it prepares a start. Only reads, writes only OUT.

usage: check_starts.py STARTS.json ROOT OUT.jsonl --engine CHECKSUM --wheels FOLDER [--mode training|evaluation] [--processes 4] [--names FILE] [--states FOLDER]
       check_starts.py --compare OUT.jsonl OUT.jsonl

STARTS is a list of dicts with ``trajectory`` and ``late`` (and perhaps ``name``, ``command``, ``recordings``: the data folder below ROOT that
holds the recording). Mode ``training`` (default) refuses piles reserved for validation or evaluation, ``evaluation`` takes only those.
Per start: whether it could be made, whether its outcome held already, whether the recording's own targets still reach the outcome from
there, how far the piece, the other pieces and the joints are then from where the recording has them, and the seconds it took.
"""
import argparse
from collections import Counter
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import ROBOT
from serve_episodes import check_pile
from so101 import arm_planner as planner
from so101.demo_recorder import ENGINES, engine
from so101.episodes import ArmPickler, ArmUnpickler, PreparedStart, Slot
from so101.policy_trial import RecordedPlayer
from so101.trajectory_data import load_trajectory


class Checked(PreparedStart):
    """As the server's, but a recording that does not succeed from here is noted, not refused."""
    went = None

    def proven(self, trajectory):
        self.went, self.outcome, self.play_s, self.physics_s = play(Slot(), self, trajectory)
        return True


def play(slot, start, trajectory):
    trial, player, going, began = slot.begin(start), RecordedPlayer(trajectory), True, time.perf_counter()
    while going:
        player.observe(**trial.observe())
        going = trial.run(player.targets()[:16])
    return trial.success, trial.outcome(), time.perf_counter() - began, trial.demo.recorder.spent


def one(job):
    row, args = job
    result = dict(name=row.get('name', row['trajectory']), trajectory=row['trajectory'], late=row['late'])
    began, worked = time.perf_counter(), time.process_time()
    try:
        data = args.root / row.get('recordings', 'data')
        build = dict(native_sha256=args.engine, settings=args.settings)
        if not hasattr(one, 'arm'):
            engine(build, args.wheels)
            one.arm = planner.Arm(str(data / 'robot' / ROBOT))
        recording = load_trajectory(data / 'trajectories' / row['trajectory'])
        check_pile(data, args.mode, recording)
        result.update(command=recording.command['phrase'], pieces=len(recording.pile.part_bytes), recorded_in=recording.doc['engine']['native_sha256'][:8])
        start = Checked(one.arm, recording, row['late'], None, allow_achieved=True, build=build)
        made = time.perf_counter() - began
        if start.went is None:  # A shifted start proves the one without the shift; here the recording's own build was asked for, or that.
            start.proven(recording)
        world, tick, target = Slot().begin(start).demo.world, start.late['tick'], recording.command['target_index']
        frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
        here, there = np.asarray(world.poses(), float), recording['body_poses_xyz_wxyz'][frame]
        off = np.linalg.norm(here[:, :3] - there[:, :3], axis=1) * 1e3
        turned = 2 * np.degrees(np.arccos(np.clip(abs(here[target, 3:] @ there[target, 3:]), 0, 1)))
        report = start.outcome
        result.update(made=True, achieved_at_start=start.late['achieved_at_start'], recording_succeeds=bool(start.went), failure=report['failure'], furthest=report['furthest'],
                      piece_off_mm=float(off[target]), piece_turned_deg=float(turned), others_off_mm=float(np.delete(off, target).max(initial=0)),
                      joints_off_mrad=float(np.abs(np.asarray(world.joints()) - recording['tick_joint_positions_rad'][tick]).max() * 1e3), shifted=bool(np.any(start.late['joint_offset'])),
                      state_mb=len(start.state) / 1e6, prepare_s=made - start.play_s, play_s=start.play_s, physics_s=start.physics_s, played_sim_s=report['progress']['simulated_s'] - start.late['time_s'])
        if args.states:  # A saved state, read back, must go on exactly as the one in memory.
            args.states.mkdir(parents=True, exist_ok=True)
            path = args.states / f"{result['name'].replace('/', '_')}.start"
            with path.open('wb') as file:
                ArmPickler(file, one.arm).dump(start)
            with path.open('rb') as file:
                again = play(Slot(), ArmUnpickler(file, one.arm).load(), recording)
            result.update(state_file_mb=path.stat().st_size / 1e6, state_same=bool(again[0] == start.went and again[1]['progress'] == report['progress']))
            path.unlink()
    except Exception as error:
        result.update(made=False, error=f'{type(error).__name__}: {error}'[:200])
    return dict(result, seconds=time.perf_counter() - began, cpu_s=time.process_time() - worked)


def summary(rows, title):
    made = [row for row in rows if row['made']]
    print(f"{title}: {len(rows)} starts, {len(made)} made; not made: {dict(Counter(row['error'][:60] for row in rows if not row['made']))}")
    for command in ('grasp', 'place', 'push', 'view'):
        some = [row for row in made if row['command'] == command]
        if some:
            open_, middle = [row for row in some if not row['achieved_at_start']], lambda name: np.median([row[name] for row in some])
            print(f"  {command:5} {len(some):3}: outcome held already in {len(some) - len(open_)}; recording's rest succeeds from {sum(row['recording_succeeds'] for row in open_)} of the other {len(open_)}"
                  f" | median off at the start: piece {middle('piece_off_mm'):.2f} mm, joints {middle('joints_off_mrad'):.1f} mrad; worst piece {max(row['piece_off_mm'] for row in some):.1f} mm"
                  f" | seconds to prepare {middle('prepare_s'):.1f}, to play {middle('play_s'):.1f} for {middle('played_sim_s'):.1f} simulated")
    if any('state_same' in row for row in made):
        print(f"  saved states read back and played: same to the digit in {sum(row.get('state_same', False) for row in made)} of {sum('state_same' in row for row in made)}")


def main():
    if '--compare' in sys.argv:
        read = lambda path: {row['name']: row for row in map(json.loads, open(path))}
        first, second = (read(path) for path in sys.argv[-2:])
        both = [name for name in first if name in second]
        print(len(both), 'starts in both')
        fine = lambda row: bool(row['made'] and row['recording_succeeds'])
        print('rest succeeds in (first, second):', dict(Counter((fine(first[name]), fine(second[name])) for name in both)))
        for name in both:
            if fine(first[name]) != fine(second[name]):
                print(' ', name, first[name].get('command'), first[name].get('pieces'), *(('fine' if fine(row) else row.get('failure') or row.get('error')) for row in (first[name], second[name])))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('starts', type=Path); parser.add_argument('root', type=Path); parser.add_argument('out', type=Path)
    parser.add_argument('--engine', required=True, help='start of the checksum of a build named in demo_recorder.ENGINES')
    parser.add_argument('--wheels', type=Path, required=True); parser.add_argument('--states', type=Path)
    parser.add_argument('--mode', choices=('training', 'evaluation'), default='training')
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    args.engine, = [name for name in ENGINES if name.startswith(args.engine)]
    from so101 import demo_recorder
    old = ENGINES[args.engine]['defaults']
    args.settings = {name: value for name, value in demo_recorder.OLD_SETTINGS.items() if name in old or name in ('LEGOPHYS_PROFILE', 'LEGOPHYS_STICK_R1')} if old else demo_recorder.ENGINE_SETTINGS
    rows, found = json.loads(args.starts.read_text()), []
    with get_context('spawn').Pool(args.processes, maxtasksperchild=20) as pool, args.out.open('w') as file:
        for row in pool.imap_unordered(one, [(row, args) for row in rows]):
            found.append(row)
            file.write(json.dumps(row) + '\n')
            file.flush()
    summary(found, args.engine[:8])


if __name__ == '__main__':
    main()
