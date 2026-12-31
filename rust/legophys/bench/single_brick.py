"""single_brick.py ENGINE [K=V ...]: one flat piece on the bare table, the arm parked. The answers are exact.

slide  start speed 400 mm/s, then free: straight, v^2 / 2 mu g = 8.16 mm further
force  a constant force through its middle, 0.5 N down and just more than friction along a line: straight, friction against it
"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import check_pushes as c
rec = c.use(Path(sys.argv[1]).resolve(), dict(x.split('=', 1) for x in sys.argv[2:]))
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
names = ['pile_1830/traj_347731a20d39c136a7e1', 'pile_0113/traj_008b198bd14cef859e22', 'pile_0265/traj_6b26ee5e5e188762aa7e', 'pile_1387/traj_7a54c7aa6c5db1995083', 'pile_1101/traj_48d1905808861530427c', 'pile_0892/traj_86be6ac1dc8863611c47']
runs = [load_trajectory(c.HOME / 'data/trajectories' / n) for n in names]
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{runs[0].doc['robot_sha256']}.json"))
parts = {json.loads(p)['part_id']: p for t in runs for p in t.pile.part_bytes}
goal = json.loads(runs[0].pile.part_bytes[runs[0].command['target_index']])['part_id']
flat = [p for p in ('3020', '3795', '3034', '3022', '3021', '3710', '3031', '3032', '3068b', '3068bpx0', '63864', '3069b', '87079') if p in parts]
DT, AT, SHOW = .002, np.array([.24, -.02]), os.environ.get('SHOW')
turned = lambda a, flip: [0., float(np.cos(a / 2)), float(np.sin(a / 2)), 0.] if flip else [float(np.cos(a / 2)), 0., 0., float(np.sin(a / 2))]


def world(name, places, flip):
    w = rec.build_world(arm.robot, [parts[name]] * len(places), [[*p[:3], *turned(p[3], flip)] for p in places], [])
    w.configure_impulse_ledger(); w.step(200)
    return w


def table_force(w):
    total, other = np.zeros(3), set()
    for first, kind, body, impulse, _ in (w.last_contact_impulses(1) or ((), 0))[0]:
        if kind == 'static': total += (-1 if first else 1) * np.asarray(impulse) / DT
        else: other.add((kind, body))
    return total, other


def run(label, w, a, ticks, drive, exact):
    u = np.array([np.cos(a), np.sin(a)]); P, F = [np.asarray(w.poses()[0])], []; touched = set()
    for k in range(ticks):
        v = np.asarray(w.velocities()); new = drive(k, v.copy(), u)
        if new is not None: w.set_velocities(new.tolist())
        w.step(1); P.append(np.asarray(w.poses()[0])); f, other = table_force(w); F.append(f); touched |= other
    P, F = np.array(P), np.array(F); V = np.diff(P[:, :3], axis=0) / DT
    yaw = np.unwrap(2 * np.arctan2(P[:, 6], P[:, 3]) if abs(P[0, 3]) > .5 or abs(P[0, 6]) > .5 else 2 * np.arctan2(P[:, 5], P[:, 4]))
    speed = np.hypot(*V[:, :2].T); ok = (speed > .01) & (F[:, 2] > 1e-5) & (np.abs(np.diff(yaw)) / DT * .015 < .1 * speed); ok[:3] = False
    A, B = F[ok, :2], -V[ok, :2]
    off = np.degrees(np.arctan2(B[:, 0] * A[:, 1] - B[:, 1] * A[:, 0], (A * B).sum(1))) if ok.any() else np.array([np.nan])
    move = (P[-1, :2] - P[0, :2]) * 1e3; along, across = move @ u, move @ [-u[1], u[0]]
    side = 100 * across / along if abs(along) > .3 else np.nan
    print(f"  {label:6s} {np.degrees(a):3.0f} deg | along {along:7.2f} mm (exact {exact:6.2f}) | sideways {side:7.2f} mm per 100 | friction off: median {np.median(off):6.2f}, 90% below {np.quantile(np.abs(off), .9):5.2f} deg, {ok.sum()} ticks | friction/load {np.median(np.hypot(*A.T) / F[ok, 2]) if ok.any() else np.nan:.2f} | turned {np.degrees(yaw[-1] - yaw[0]):6.2f} deg | lifted {(P[:, 2].max() - P[0, 2]) * 1e3:.3f} mm {touched or ''}", flush=True)
    if SHOW and label == SHOW:
        for k in range(0, ticks, 5): print('     ', k, 'speed mm/s', np.round(V[k] * 1e3, 1), 'table N', np.round(F[k], 4))


ONLY = os.environ.get('ONLY')  # e.g. slide20: just that case, for the target alone
for name, flip in [(goal, True), *[(n, False) for n in flat[:2]]][:1 if ONLY else None]:
    z = np.asarray(world(name, [[*AT, .01, 0.]], flip).poses()[0])[2]
    w = world(name, [[*AT, z, 0.]], flip)
    m = float(w.body_mass_properties()[0]['mass_kg'] if 'mass_kg' in w.body_mass_properties()[0] else json.loads(parts[name])['inertial']['mass']) if True else 0
    pose = np.asarray(w.poses()[0]); print(name, 'upside down' if flip else '', f'{m * 1e3:.2f} g, stands at', np.round(pose * 1e3, 2)[:3], flush=True)
    for deg in (0, 20, 45, 70):
        a = np.radians(deg)
        def start(k, v, u):
            if k < 3: v[0] = [*(u * .4), 0, 0, 0, 0]; return v
        if not ONLY or ONLY == f'slide{deg}':
            run('slide', world(name, [[*AT, z, 0.]], flip), a, 60, start, 8.16 + 2 * .4 * DT * 1e3 - 2 * .5 * 9.81 * DT ** 2 * 1e3)
        def force(k, v, u, down=.5, more=1.02):
            g = down / m * DT; level = more * (down + m * 9.81) / m * DT
            v[0, 2] -= g; v[0, :2] += u * level; return v
        if not ONLY or ONLY == f'force{deg}':
            run('force', world(name, [[*AT, z, 0.]], flip), a, 100, force, .5 * .02 * (.5 + m * 9.81) / m * .2 ** 2 * 1e3)
