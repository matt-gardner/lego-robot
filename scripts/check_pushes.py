"""Replay three recorded pushes in an engine build: a quick check for solver changes that are not equal to the last bit.

    python scripts/check_pushes.py ENGINE_FOLDER [--set LEGOPHYS_X=1 ...] [--out FOLDER] [--workers 3]

ENGINE_FOLDER holds an unpacked wheel (``legophys/_native*``). These pushes come out alike in 0.6.23, in 0.6.24 and with
512 sweeps per substep, but two faster settings that passed solver tests lost them. All three must succeed, and in
pile_1215 the hand must press about as hard as before. Passing says little about grasps; it is a first filter.
The printed checksum covers joints, jaw forces and final poses: equal checksums mean equal runs.
"""
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get('LEGO_ROBOT_DATA', '/mnt/dockyard/lego-robot-data'))
PUSHES = {  # Millimetres from the goal in 0.6.23, 0.6.24 and 0.6.24 with 512 sweeps.
    'pile_1215/traj_8345ba915189c38e0b93': (.6, .6, .6),
    'pile_0946/traj_ac6888de474ce7b2279a': (4.8, 4.6, 4.8),
    'pile_1946/traj_7892f8e2744e4ed83345': (4.8, 3.4, 5.5)}
PRESSING, PRESS_N = slice(2900, 5000), 8.2  # Ticks of the long press in pile_1215, and the mean jaw force there in 0.6.24.


def use(folder, settings):
    """Make the recorder accept this build and these settings on top of those of 0.6.24."""
    from so101 import demo_recorder as recorder
    sys.path.insert(0, str(folder))
    checksum = hashlib.sha256(next(Path(folder).glob('legophys/_native*')).read_bytes()).hexdigest()
    known = recorder.ENGINES.get(checksum)
    if known is None:
        recorder.ENGINES[checksum] = dict(commit='local', defaults=recorder.ENGINES[recorder.ENGINE_SHA256]['defaults'])
    usual = dict(recorder.ENGINE_SETTINGS) if known else recorder.ENGINE_SETTINGS | {'LEGOPHYS_STICK_FILTER': '1'}
    recorder.ENGINE_SHA256, recorder.ENGINE_SETTINGS = checksum, usual | settings
    recorder.engine(wheels=HOME / 'data/engine')
    return recorder


def replay(folder, settings, name):
    recorder = use(folder, settings)
    from so101 import arm_planner as planner
    from so101.trajectory_data import load_trajectory
    t = load_trajectory(HOME / 'data/trajectories' / name)
    arm = planner.Arm(str(HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
    scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
    demo = recorder.Demonstration(arm, scene, 'push', t.command['target_index'], dict(goal=t.command['goal_xy']), saved=True)
    rec, before, force = demo.recorder, None, []
    for phase, request in zip(t['tick_phase'], t['requested_joint_targets_rad'], strict=True):
        if before is None and phase == 'approach':
            before = demo.centre()
        rec.phase, rec.request = str(phase), np.asarray(request, float)
        rec.tick()
        jaws = [0., 0.]
        for kind, link, _, normal in rec._contacts()[0]:
            if kind == 'arm' and link in (4, 5):
                jaws[link - 4] += float(np.linalg.norm(normal)) / recorder.DT
        force.append(jaws)
    good, report = demo.push_result(before)
    run = [np.asarray(x, float) for x in (rec.q, force, demo.world.poses())]
    return dict(name=name, success=bool(good), goal_mm=report['goal_error_mm'], press_n=float(run[1].max(1)[PRESSING].mean()),
                depth_mm=float(demo.world.arm_depth() * 1e3), seconds=float(np.sum(rec.step_seconds)),
                checksum=hashlib.sha256(b''.join(x.tobytes() for x in run)).hexdigest()[:16])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('engine', type=Path)
    parser.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--out', type=Path, help='write the results to this JSON file')
    parser.add_argument('--one', help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.one:  # One push per process: a process keeps its engine settings.
        print('RESULT', json.dumps(replay(options.engine.resolve(), dict(x.split('=', 1) for x in options.set), options.one)))
        return 0

    def run(name):
        command = [sys.executable, __file__, str(options.engine), '--one', name, '--set', *options.set]
        done = subprocess.run(command, capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith('RESULT ')]
        if done.returncode or not lines:
            raise RuntimeError(f'{name} did not run:\n{done.stderr[-2000:]}')
        return json.loads(lines[-1][7:])

    with ThreadPoolExecutor(options.workers) as pool:
        results = list(pool.map(run, PUSHES))
    bad = 0
    for r in results:
        faults = [] if r['success'] else ['push failed']
        if r['name'].startswith('pile_1215') and abs(r['press_n'] / PRESS_N - 1) > .1:
            faults.append(f"presses with {r['press_n']:.1f} N instead of {PRESS_N}")
        if r['depth_mm'] > .5:
            faults.append(f"hand {r['depth_mm']:.1f} mm inside something")
        bad += bool(faults)
        print(f"{'BAD ' if faults else 'good'} {r['name'][:9]} {r['goal_mm']:5.1f} mm from the goal (before: {', '.join(map(str, PUSHES[r['name']]))})",
              f"{r['seconds']:4.0f} s  {r['checksum']}", '; '.join(faults))
    if options.out:
        options.out.write_text(json.dumps(results, indent=1))
    return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main())
