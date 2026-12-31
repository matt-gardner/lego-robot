"""Replay recorded pushes in an engine build, to tell harmful engine changes from harmless ones.

    python scripts/check_pushes.py ENGINE_FOLDER [--offsets 8] [--set LEGOPHYS_X=1 ...] [--out FILE] [--workers 3]

ENGINE_FOLDER holds an unpacked wheel (``legophys/_native*``).

Without ``--offsets`` three pushes run once and their checksums (joints, jaw forces, final poses) are compared with those of
0.6.24: this is for changes that must keep every bit, and only for the settings of 0.6.24. If a checksum differs, whether
the push succeeds says nothing: 0.6.24 itself loses pile_0946 and pile_1946 after offsets of 1e-7 rad.

``--offsets N`` is for all other changes. Seven pushes run N times each, every time with another constant offset of the
arm's targets (standard deviation 1e-7 rad, the same for the same number). 0.6.24 makes all of them 8 of 8 times. Judge a
change by its successes over all of them. Passing says nothing about grasps.
"""
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get('LEGO_ROBOT_DATA', '/mnt/dockyard/lego-robot-data'))
EXACT = {  # Checksums of 0.6.24.
    'pile_1215/traj_8345ba915189c38e0b93': '3fc975d7859a5516',
    'pile_0946/traj_ac6888de474ce7b2279a': 'dd33297f2700fbfd',
    'pile_1946/traj_7892f8e2744e4ed83345': '030e7f457da04a19'}
STEADY = {  # Least and most millimetres from the goal in 0.6.24 with the offsets 0 to 7; up to 8 count as success.
    'pile_1387/traj_7a54c7aa6c5db1995083': (1.5, 1.5),
    'pile_1830/traj_347731a20d39c136a7e1': (2.6, 4.5),
    'pile_1002/traj_e1ab4bb40a87c17f626c': (2.8, 2.8),
    'pile_1215/traj_8345ba915189c38e0b93': (.6, 1.6),
    'pile_1101/traj_48d1905808861530427c': (.9, 2.9),
    'pile_0914/traj_dedfbb11ab6fdeda6707': (3.7, 4.5),
    'pile_0892/traj_86be6ac1dc8863611c47': (.4, 6.3)}
SIZE = 1e-7  # Radians.
PRESSING, PRESS_N = slice(2900, 5000), (7.4, 8.5)  # Ticks of the long press in pile_1215, and the mean jaw force there in 0.6.24.


def use(folder, settings):
    """Make the recorder accept this build and these settings on top of those of 0.6.24."""
    from so101 import demo_recorder as recorder
    sys.path.insert(0, str(folder))
    checksum = hashlib.sha256(next(Path(folder).glob('legophys/_native*')).read_bytes()).hexdigest()
    known = recorder.ENGINES.get(checksum)
    if known is None:
        recorder.ENGINES[checksum] = dict(commit='local', defaults={})
    if known or any(Path(folder).glob('legophys-0.6*')):
        usual = recorder.ENGINE_SETTINGS | ({} if known else {'LEGOPHYS_STICK_FILTER': '1'})
    else:  # From 0.7 on there is only one step, and the settings of the older solver are gone.
        usual = {'LEGOPHYS_PROFILE': 'exact'}
    recorder.ENGINE_SHA256, recorder.ENGINE_SETTINGS = checksum, usual | settings
    recorder.engine(wheels=HOME / 'data/engine')
    return recorder


def replay(folder, settings, name, offset):
    recorder = use(folder, settings)
    from so101 import arm_planner as planner
    from so101.trajectory_data import load_trajectory
    shift = np.zeros(6) if offset is None else np.random.default_rng(offset).normal(size=6) * SIZE
    t = load_trajectory(HOME / 'data/trajectories' / name)
    arm = planner.Arm(str(HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
    scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
    demo = recorder.Demonstration(arm, scene, 'push', t.command['target_index'], dict(goal=t.command['goal_xy']), saved=True)
    rec, before, force = demo.recorder, None, []
    for phase, request in zip(t['tick_phase'], t['requested_joint_targets_rad'], strict=True):
        if before is None and phase == 'approach':
            before = demo.centre()
        rec.phase, rec.request = str(phase), np.asarray(request, float) + shift
        rec.tick()
        jaws = [0., 0.]
        for kind, link, _, normal in rec._contacts()[0]:
            if kind == 'arm' and link in (4, 5):
                jaws[link - 4] += float(np.linalg.norm(normal)) / recorder.DT
        force.append(jaws)
    good, report = demo.push_result(before)
    run = [np.asarray(x, float) for x in (rec.q, force, demo.world.poses())]
    return dict(name=name, offset=offset, success=bool(good), goal_mm=report['goal_error_mm'], press_n=float(run[1].max(1)[PRESSING].mean()),
                depth_mm=float(demo.world.arm_depth() * 1e3), seconds=float(np.sum(rec.step_seconds)),
                checksum=hashlib.sha256(b''.join(x.tobytes() for x in run)).hexdigest()[:16])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('engine', type=Path)
    parser.add_argument('--offsets', type=int, default=0, metavar='N', help='run the steady pushes with the offsets 0 to N-1')
    parser.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--out', type=Path, help='write the results to this JSON file')
    parser.add_argument('--one', nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.one:  # One push per process: a process keeps its engine settings.
        name, offset = options.one
        settings = dict(x.split('=', 1) for x in options.set)
        print('RESULT', json.dumps(replay(options.engine.resolve(), settings, name, None if offset == '-' else int(offset))))
        return 0

    def run(job):
        name, offset = job
        command = [sys.executable, __file__, str(options.engine), '--one', name, '-' if offset is None else str(offset), '--set', *options.set]
        done = subprocess.run(command, capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith('RESULT ')]
        if done.returncode or not lines:
            raise RuntimeError(f'{name} did not run:\n{done.stderr[-2000:]}')
        return json.loads(lines[-1][7:])

    jobs = [(name, k) for k in range(options.offsets) for name in STEADY] or [(name, None) for name in EXACT]
    with ThreadPoolExecutor(options.workers) as pool:
        results = list(pool.map(run, jobs))
    if options.out:
        options.out.write_text(json.dumps(results, indent=1))
    if not options.offsets:
        for r in results:
            print('equal    ' if r['checksum'] == EXACT[r['name']] else 'DIFFERENT', r['name'][:9], r['checksum'], f"{r['goal_mm']:.1f} mm from the goal, {r['seconds']:.0f} s")
        return int(any(r['checksum'] != EXACT[r['name']] for r in results))
    for name, (least, most) in STEADY.items():
        mine = [r for r in results if r['name'] == name]
        notes = [f"{sum(r['success'] for r in mine)} of {len(mine)}", 'mm from the goal ' + ' '.join(f"{r['goal_mm']:.1f}" for r in mine), f'(0.6.24: {least} to {most})']
        if name.startswith('pile_1215'):
            notes.append(f"pressing with {min(r['press_n'] for r in mine):.1f} to {max(r['press_n'] for r in mine):.1f} N (0.6.24: {PRESS_N[0]} to {PRESS_N[1]})")
        if max(r['depth_mm'] for r in mine) > .5:
            notes.append(f"HAND {max(r['depth_mm'] for r in mine):.1f} mm INSIDE SOMETHING")
        print(name[:9], *notes)
    lost = sum(not r['success'] for r in results)
    print(f'{len(results) - lost} of {len(results)} successes')
    return int(lost > 0)


if __name__ == '__main__':
    sys.exit(main())
