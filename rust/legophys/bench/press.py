"""Time the engine by phase: press.py CASE [--wheel DIR] [--set KEY=VALUE ...] [--out FILE]

CASE is ``free:FOLDER``, ``table:FOLDER``, ``pieces:FOLDER`` or ``replay:FOLDER``; FOLDER is a recording. ``replay`` follows its requested targets.
The first three lower the closed hand onto a spot with stiff position control: free above the pile, on the bare table,
or on the densest spot of the pile. Prints one JSON line: seconds of computing per simulated second, by phase.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument('case'); parser.add_argument('--wheel'); parser.add_argument('--set', nargs='*', default=[]); parser.add_argument('--out')
parser.add_argument('--no-profile', action='store_true'); parser.add_argument('--ticks', type=int, default=1000); parser.add_argument('--save')
parser.add_argument('--start', type=int, default=0); parser.add_argument('--depth', type=float, default=-.012)
parser.add_argument('--states', help='save the world here every 50 ticks, for one_tick.py (not for replays)')
parser.add_argument('--wall', action='store_true', help='elapsed time instead of processor time; needed if the engine uses threads')
parser.add_argument('--jitter', type=int, help='seed of random offsets of 1e-7 rad on every requested target of a replay')
args = parser.parse_args()
clock = time.perf_counter if args.wall else time.thread_time  # Processor time holds still when others use the machine.
if args.wheel:
    sys.path.insert(0, args.wheel)
SETTINGS = {'LEGOPHYS_PROFILE': 'exact', 'LEGOPHYS_STICK_R1': '1', 'LEGOPHYS_STICK_DESAXCE': '0', 'LEGOPHYS_REST_REUSE': '1', 'LEGOPHYS_STILL_PAIRS': '1',
            'LEGOPHYS_REST_LIMIT': '1e-3', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '1e-3', 'LEGOPHYS_FAST_ROWS': '1', 'LEGOPHYS_GRIP_LOCAL': '64',
            'LEGOPHYS_GRIP_SETTLED': '1e-2', 'LEGOPHYS_STICK_FILTER': '1'}
SETTINGS |= dict(s.split('=', 1) for s in args.set)
if not args.no_profile:
    SETTINGS['LEGOPHYS_PROFILE_NARROW'] = '1'
os.environ.update(SETTINGS)
import numpy as np
import legophys
from so101 import arm_planner as planner, demo_recorder
demo_recorder.engine.active = ('bench', SETTINGS)
demo_recorder.engine = lambda *a, **k: legophys
demo_recorder.time = SimpleNamespace(**vars(time) | dict(perf_counter=clock))
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/dockyard/lego-robot-data/data')
arm = planner.Arm(str(sorted((DATA / 'robot').glob('robot-6d84*.json'))[0]))
kind, _, name = args.case.partition(':')
steps, joints, poses, depth, arm_contacts, forces, watched = [], [], [], [], [], [], None


def note(world, took):
    steps.append(took)
    if len(steps) % 10 == 0:
        joints.append(world.joints()); poses.append(world.poses()); depth.append(world.arm_depth()); arm_contacts.append(len(world.current_arm_contacts()))
        if watched is not None:  # What pushed one piece, row by row in the ledger's order.
            rows, gravity = world.last_contact_impulses(watched) or ((), (0., 0., 0.))
            digest = hashlib.sha256(repr((rows, gravity, world.velocities())).encode()).digest()
            forces.append(np.frombuffer(digest[:8], np.uint32).astype(float))


def finish(world, extra):
    s = np.array(steps); half = len(s) // 2
    got = world.narrow_profile() if not args.no_profile else {}
    stages = {n: [r['calls'], round(r['wall_s'] / (len(s) * .002), 4)] for n, r in got.get('stages', {}).items() if r['calls']}
    row = dict(case=args.case, set=args.set, jitter=args.jitter, bodies=len(world.poses()), ticks=len(s), real=round(s.sum() / (len(s) * .002), 3), second_half=round(s[half:].sum() / ((len(s) - half) * .002), 3),
               arm_contacts=int(np.median(arm_contacts[len(arm_contacts) // 2:] or [0])), depth_um=round(float(np.max(depth or [0])) * 1e6, 1), load=os.getloadavg()[0],
               stages=stages, counts={k: v for k, v in got.items() if k not in ('stages', 'pair_rows', 'scope')}, rest=world.rest_counts(), **extra)
    print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, 'a') as f:
            f.write(json.dumps(row) + '\n')
    if args.save:
        np.savez(args.save, steps=s, joints=np.array(joints), poses=np.array(poses), depth=np.array(depth), forces=np.array(forces))


if kind == 'replay':
    t = load_trajectory(name)
    command, target, requested, phases = t.command['phrase'], t.command['target_index'], t['requested_joint_targets_rad'], t['tick_phase']
    if args.jitter is not None:
        requested = requested + np.random.default_rng(args.jitter).normal(0, 1e-7, np.shape(requested))
    scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
    demo = demo_recorder.Demonstration(arm, scene, command, target, dict(goal=t.command['goal_xy']), saved=True)
    recorder, before, world, watched = demo.recorder, None, demo.world, target + 1
    first = dict(grasp=('hold', demo.in_hand), place=('rest', lambda: demo.pose), push=('approach', demo.centre)).get(command)
    if not args.no_profile:
        world.narrow_profile(reset=True)
    began = clock()
    for phase, request in zip(phases, requested, strict=True):
        if first and before is None and phase == first[0]:
            before = first[1]()
        recorder.phase, recorder.request = str(phase), np.asarray(request, float)
        recorder.tick()
        note(world, recorder.step_seconds[-1])
    whole = clock() - began
    success, report = (True, {}) if command == 'view' else getattr(demo, f'{command}_result')(before)  # A view needs only poses.
    by = {p: round(float(np.sum(np.array(steps)[phases == p]) / (np.sum(phases == p) * .002)), 2) for p in dict.fromkeys(phases.tolist())}
    finish(world, dict(command=command, success=bool(success), recorded=t.doc['success'], report={k: (round(v, 3) if isinstance(v, float) else v) for k, v in report.items()}, by_phase=by,
                       python_share=round(1 - sum(steps) / whole, 3)))
else:
    t = load_trajectory(name)  # The pile as this recording found it, in the arm's reach.
    P = np.asarray(t['body_poses_xyz_wxyz'][0], float)
    grid = [(x, y) for x in np.arange(.14, .3, .01) for y in np.arange(-.2, .2, .01)]
    near = lambda p: np.linalg.norm(P[:, :2] - p, axis=1)
    spot = max(grid, key=(lambda p: (near(p) < .05).sum()) if kind == 'pieces' else (lambda p: near(p).min()))
    up = arm.robot.ik(arm.world, 'grasp', [*spot, .06], 0., seed=arm.home.tolist())
    low = arm.robot.ik(arm.world, 'grasp', [*spot, args.depth], 0., seed=list(up[0]))
    q, end = (np.r_[np.asarray(s[0])[:5], .3] for s in (up, low))
    arm.robot.doc['description']['q'] = q.tolist()  # The arm starts above the spot.
    world = demo_recorder.build_world(arm.robot, t.pile.part_bytes, P, t.static_boxes, saved=True)
    world.control(q.tolist())
    world.step(250)
    if not args.no_profile:
        world.narrow_profile(reset=True)
    for k in range(args.ticks):  # Down in half the time, then pressing.
        u = 0. if kind == 'free' else min(1., (k + 1) / (args.ticks / 2))
        world.control((q + (end - q) * u).tolist())
        s = clock(); world.step(1); note(world, clock() - s)
        if args.states and k % 50 == 49:
            Path(args.states).mkdir(parents=True, exist_ok=True)
            (Path(args.states) / f"pressed-{name.split('/')[-2]}-{k:05}.state").write_bytes(world.save())
    finish(world, dict(spot=[round(float(v), 2) for v in spot]))
