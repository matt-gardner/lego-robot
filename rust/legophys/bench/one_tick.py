"""How well and how fast settings solve single ticks in which the arm touches pieces.

one_tick.py make FOLDER RECORDING ... [--wheel DIR]      save up to --count states per recording
one_tick.py run FOLDER NAME [--wheel DIR] [--set K=V ...]  one tick from each state; saves FOLDER/NAME.npz
one_tick.py compare FOLDER REFERENCE NAME ...            errors against a run, best one with many sweeps

A tick from the same state shows a solver's own error; over a whole recording rounding alone can send pieces elsewhere.
Errors are those of the first tick, times those of the next four. LEGOPHYS_NEWTON_SUBSTEPS and _AGAIN only act from the
second tick on: to see their errors, set LEGOPHYS_SUBSTEPS and LEGOPHYS_NEWTON_FIRST to the same values.
States hold for builds with the same world layout only.
"""
import argparse, os, sys, time
from pathlib import Path

import numpy as np

SETTINGS = {'LEGOPHYS_PROFILE': 'exact', 'LEGOPHYS_STICK_R1': '1', 'LEGOPHYS_STICK_DESAXCE': '0', 'LEGOPHYS_REST_REUSE': '1', 'LEGOPHYS_STILL_PAIRS': '1',
            'LEGOPHYS_REST_LIMIT': '1e-3', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '1e-3', 'LEGOPHYS_FAST_ROWS': '1', 'LEGOPHYS_GRIP_LOCAL': '64',
            'LEGOPHYS_GRIP_SETTLED': '1e-2', 'LEGOPHYS_STICK_FILTER': '1'}


def make(folder, recordings, count):
    from so101 import arm_planner as planner, demo_recorder
    import legophys
    demo_recorder.engine.active = ('bench', SETTINGS)
    demo_recorder.engine = lambda *a, **k: legophys
    from so101.trajectory_data import load_trajectory
    data = Path('/mnt/dockyard/lego-robot-data/data')
    arm = planner.Arm(str(sorted((data / 'robot').glob('robot-6d84*.json'))[0]))
    folder.mkdir(parents=True, exist_ok=True)
    for name in recordings:
        t = load_trajectory(data / 'trajectories' / name)
        scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
        demo = demo_recorder.Demonstration(arm, scene, t.command['phrase'], t.command['target_index'], dict(goal=t.command['goal_xy']), saved=True)
        states = []
        for tick, (phase, request) in enumerate(zip(t['tick_phase'], t['requested_joint_targets_rad'], strict=True)):
            if tick % 25 == 0 and demo.world.current_arm_contacts():
                states.append((tick, demo.world.save()))
            demo.recorder.phase, demo.recorder.request = str(phase), np.asarray(request, float)
            demo.recorder.tick()
        for i in np.unique(np.linspace(0, len(states) - 1, min(count, len(states))).round().astype(int)):
            tick, state = states[i]
            (folder / f"{name.split('/')[0]}-{tick:05}.state").write_bytes(state)
        print(name, len(states), 'states', flush=True)


def run(folder, name, repeats):
    import legophys
    rows = {}
    for file in sorted(folder.glob('*.state')):
        state, took = file.read_bytes(), []
        for _ in range(repeats):
            world = legophys.World.restore(state)
            world.step(1)
            speeds, joints = np.asarray(world.velocities()), np.asarray(world.joints())
            extra = {}
            if os.environ.get('LEGOPHYS_PROFILE_NARROW') == '1':
                got = world.narrow_profile(reset=True)
                extra = dict(rounds=got['rounds'], ended=got['rounds_ended_settled_stuck_limit'], direct=got.get('direct_solved_given_up', (0, 0)))
            began = time.thread_time()  # A restored world first rebuilds its caches: the time is that of the next ticks.
            world.step(4)
            took.append((time.thread_time() - began) / 4)
        rows[file.stem] = dict(took=min(took), speeds=speeds, joints=joints, **extra)
    np.savez(folder / f'{name}.npz', **{k: np.array(v, dtype=object) for k, v in rows.items()})


def compare(folder, names):
    runs = [dict(np.load(folder / f'{n}.npz', allow_pickle=True)) for n in names]
    keys = [k for k in runs[0] if all(k in r for r in runs)]
    print(f'{len(keys)} states; largest speed error of a piece against {names[0]}, mm/s: median, 90%, 99%, worst; mean time per tick, ms')
    for name, r in zip(names, runs):
        errors, joint, took = [], [], []
        for k in keys:
            a, b = runs[0][k].item(), r[k].item()
            errors.append(np.linalg.norm(a['speeds'][:, :3] - b['speeds'][:, :3], axis=1).max() * 1e3)
            joint.append(np.abs(a['joints'] - b['joints']).max() * 1e6)
            took.append(b['took'] * 1e3)
        e = np.percentile(errors, [50, 90, 99, 100])
        counts = [sum(np.array([r[k].item().get('rounds', 0), *r[k].item().get('ended', (0, 0, 0)), *r[k].item().get('direct', (0, 0))]) for k in keys)]
        print(f'{name:24}', *(f'{x:9.4f}' for x in e), f'  joints, urad: {np.percentile(joint, 90):8.4f} {max(joint):8.4f}   {np.mean(took):8.2f} ms',
              ' rounds, ended settled/stuck/limit, direct solves, given up:', *counts[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=['make', 'run', 'compare']); parser.add_argument('folder', type=Path); parser.add_argument('names', nargs='+')
    parser.add_argument('--wheel'); parser.add_argument('--set', nargs='*', default=[]); parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.wheel:
        sys.path.insert(0, args.wheel)
    SETTINGS |= dict(s.split('=', 1) for s in args.set)
    os.environ.update(SETTINGS)
    if args.what == 'make':
        make(args.folder, args.names, args.count)
    elif args.what == 'run':
        run(args.folder, args.names[0], args.repeats)
    else:
        compare(args.folder, args.names)
