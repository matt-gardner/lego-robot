"""slope.py ENGINE [K=V ...]: one flat piece on a tilted plate. Friction coefficient mu holds it up to atan(mu), exactly.

At 0.9 of that angle it must stay (1 s); at 1.1 it must slide straight down with g (sin - mu cos) (0.2 s). The plate is
turned about the vertical and the piece is not, because along the world's axes a wrong friction direction does not show.
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import check_pushes as c

recorder = c.use(Path(sys.argv[1]).resolve(), dict(x.split('=', 1) for x in sys.argv[2:]))
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

G, DT, HALF = 9.81, recorder.DT, .01
t = load_trajectory(c.HOME / 'data/trajectories/pile_1830/traj_347731a20d39c136a7e1')
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
parts = {json.loads(p)['part_id']: p for p in t.pile.part_bytes}


def product(a, b):
    (w, x, y, z), (W, X, Y, Z) = a, b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def turn(q, v):
    return product(product(q, [0, *v]), q * [1, -1, -1, -1])[1:]


about = lambda axis, a: np.r_[np.cos(a / 2), np.sin(a / 2) * np.eye(3)[axis]]


def world(name, tilt, yaw, lift):
    plate = product(about(2, yaw), about(1, tilt))  # The fall line is the plate's +x.
    middle = np.array([.0, .6, .5])  # Far from arm and table.
    at = middle + turn(plate, [0, 0, HALF + lift])
    return recorder.build_world(arm.robot, [parts[name]], [[*at, *product(plate, about(2, -yaw))]], [(middle.tolist(), [.3, .3, HALF], plate.tolist())]), plate


for name in [p for p in ('3795', '3021', '3020', '3034', '3710') if p in parts][:2]:
    flat = recorder.build_world(arm.robot, [parts[name]], [[.24, -.02, .01, 1, 0, 0, 0]], [])
    flat.step(200)
    lift = flat.poses()[0][2]
    mu = 1.  # The engine's value for pieces on table and walls; the slides below would show another one.
    print(name, f'friction coefficient {mu}, slips above {np.degrees(np.arctan(mu)):.1f} deg', flush=True)
    for share, ticks in ((.9, 500), (1.1, 100)):
        for yaw in (0, 20, 45, 70):
            tilt = share * np.arctan(mu)
            w, plate = world(name, tilt, np.radians(yaw), lift + 2e-6)
            first = np.asarray(w.poses()[0][:3]); w.step(ticks)
            down, side, off = turn(plate * [1, -1, -1, -1], np.asarray(w.poses()[0][:3]) - first) * 1e3
            exact = max(0., .5 * G * (np.sin(tilt) - mu * np.cos(tilt)) * (ticks * DT) ** 2 * 1e3)
            print(f'  slope {np.degrees(tilt):4.1f} deg, fall line {yaw:2d} deg from x | down {down:8.3f} mm (exact {exact:7.3f}) | sideways {side:7.3f} mm | off the plate {off:6.3f} mm', flush=True)
