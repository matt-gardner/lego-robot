"""turning.py ENGINE [K=V ...] | turning.py mujoco: how a lone tile turns that is dragged over the bare table by one point.

The tile (2431, 32 x 8 mm, 0.66 g, on its smooth face) hangs on a soft spring, sideways only, whose other end moves at 100 mm/s;
the same point carries a constant load downwards. Both are worked out from the state at the start of each 2 ms tick and held, so every engine gets the same rule and the table is the only contact. The point lies at the height of the table: nothing tips.
Prints turning (deg) and place of the middle after 0.4 s.
MuJoCo: 0.05 ms steps, elliptic cone, hard contacts; four corners, and 17 x 5 points over the face (`face`).
"""
import json, os, sys
from pathlib import Path
import numpy as np

DT, TICKS, MU, SPRING, SPEED, G = .002, 200, 1., 20., .1, 9.81
HALF, AT = np.array([.016, .004]), np.array([.24, -.02])
CASES = [(point, load, way) for point in ('corner', 'side', 'end') for load in (0., .05, .3) for way in (0, 30, 60, 90, 120, 150)]
ARM = dict(corner=(-1., 1.), side=(-.5, 1.), end=(-1., 0.))
HIGH = 0.
if os.environ.get('PUSH'):  # A finger that shoves the top of a corner inwards and down, as in the push of pile_1830.
    HIGH = .0028; CASES = [('corner', load, way) for load in (.1, .2, .3) for way in (-75, -60, -45, -33, -20, -10)]


def turn(q, v):
    w, u = q[0], np.asarray(q[1:]); return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def pull(k, place, q, v, spin, com, point, load, way, damp=.05):
    """Force and torque about the centre of mass, world axes; `point` in the frame that lies flat on the table."""
    r = turn(q, point - com); at = place + r
    end = AT + point[:2] + SPEED * DT * k * np.array([np.cos(way), np.sin(way)])
    f = np.array([*(SPRING * (end - at[:2]) - damp * (v + np.cross(spin, r))[:2]), -load])
    return f, np.cross(r, f)


def show(label, yaw, move, tilt):
    print(f'{label:22s} turned {np.degrees(yaw):8.2f} deg | middle moved {move[0] * 1e3:7.2f} {move[1] * 1e3:7.2f} mm | tilt most {np.degrees(tilt):.2f}', flush=True)


def flat_yaw(q): return 2 * np.arctan2(q[3], q[0])


if sys.argv[1] == 'mujoco':
    import mujoco
    body = json.load(open('/tmp/slow/tile.json')); com, mass, inertia = np.array(body['com']), body['mass'], np.array(body['inertia'])
    for support in ('corners', 'face'):
        spec = mujoco.MjSpec(); o = spec.option
        o.timestep, o.cone, o.impratio, o.solver, o.iterations, o.tolerance = 5e-5, mujoco.mjtCone.mjCONE_ELLIPTIC, 100, mujoco.mjtSolver.mjSOL_NEWTON, 100, 1e-12
        floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1]); floor.friction = [MU, 0, 0]; floor.solref = [1e-3, 1]; floor.condim = 3
        b = spec.worldbody.add_body(pos=[*AT, 0]); b.add_freejoint(); b.explicitinertial = True; b.mass = mass; b.ipos = com; b.fullinertia = [*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2]]
        X, Y = ([-1, 1], [-1, 1]) if support == 'corners' else (np.linspace(-1, 1, 17), np.linspace(-1, 1, 5))
        R = 1e-4
        for x in X:
            for y in Y:
                g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[R, 0, 0], pos=[x * HALF[0], y * HALF[1], R]); g.friction = [MU, 0, 0]; g.condim = 3; g.solref = [1e-3, 1]; g.contype, g.conaffinity = 1, 0
        m = spec.compile()
        for point, load, way in CASES:
            d = mujoco.MjData(m)
            for _ in range(400): mujoco.mj_step(m, d)
            q0 = d.qpos.copy(); tilt = 0.; p = np.array([*(np.array(ARM[point]) * HALF), HIGH])
            for k in range(TICKS):
                mujoco.mj_forward(m, d); rot = d.xmat[1].reshape(3, 3)
                f, t = pull(k, d.xipos[1].copy(), d.qpos[3:7], d.qvel[:3] + np.cross(rot @ d.qvel[3:6], rot @ com), rot @ d.qvel[3:6], com, p, load, np.radians(way))
                d.xfrc_applied[1] = [*f, *t]
                for _ in range(round(DT / o.timestep)): mujoco.mj_step(m, d)
                tilt = max(tilt, np.arccos(min(1., d.xmat[1][8])))
            show(f'{point} {load} N {way}', flat_yaw(d.qpos[3:7]), (d.xipos[1] - q0[:3] - com)[:2], tilt) if support == 'corners' else show(f'face {point} {load} N {way}', flat_yaw(d.qpos[3:7]), (d.xipos[1] - q0[:3] - com)[:2], tilt)
    sys.exit()

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import check_pushes as c
rec = c.use(Path(sys.argv[1]).resolve(), dict(x.split('=', 1) for x in sys.argv[2:]))
from so101 import arm_planner as planner
from so101.demo_recorder import rotation
from so101.trajectory_data import load_trajectory
t = load_trajectory(c.HOME / 'data/trajectories/pile_1830/traj_347731a20d39c136a7e1')
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json")); raw = t.pile.part_bytes[t.command['target_index']]
inert = json.loads(raw)['inertial']; OVER = np.diag([1., -1., -1.])  # Upside down: half a turn about x.
axes = OVER @ rotation(np.array(inert['principal_axes_wxyz'])); inertia = axes @ np.diag(inert['diagonal_kg_m2']) @ axes.T
com, mass = OVER @ np.array(inert['center_of_mass_m']), inert['mass_kg']
json.dump(dict(com=com.tolist(), mass=mass, inertia=inertia.tolist()), open('/tmp/slow/tile.json', 'w'))
for point, load, way in CASES:
    w = rec.build_world(arm.robot, [raw], [[*AT, -.003, 0, 1, 0, 0]], []); w.step(50)
    p = np.array([*(np.array(ARM[point]) * HALF), HIGH]); tilt = 0.
    def now():
        pose = np.asarray(w.poses()[0]); q = pose[3:]  # q = flat turn times half a turn about x.
        flat = np.array([q[1], -q[0], -q[3], q[2]]); v = np.asarray(w.velocities()[0])
        return pose[:3] + turn(q, np.array(inert['center_of_mass_m'])), flat, v[:3], v[3:]
    first = now()[0]
    for k in range(TICKS):
        place, q, v, spin = now(); R = rotation(q)
        f, torque = pull(k, place, q, v, spin, com, p, load, np.radians(way))
        w.set_velocities([[*(v + f / mass * DT), *(spin + np.linalg.solve(R @ inertia @ R.T, torque) * DT)]]); w.step(1)
        tilt = max(tilt, np.arccos(min(1., abs(rotation(now()[1])[2, 2]))))
    place, q, *_ = now()
    show(f'{point} {load} N {way}', flat_yaw(q), (place - first)[:2], tilt)
