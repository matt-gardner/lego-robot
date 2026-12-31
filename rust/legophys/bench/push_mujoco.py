"""push_mujoco.py NAME TRACE.npz ...: MuJoCo as judge of a recorded push in which nothing but the hand and the table touches the piece.

The hand's two last links follow the path they took in TRACE (trace_push.py), as if infinitely strong, against the exact convex
parts of links and piece; 0.1 ms steps, elliptic cone. If an engine's piece moves as MuJoCo's does under that engine's own hand
path, its contacts are right. Friction as in the engine: table 1, hand MU (environment, default 1), and the hand
resists twisting (5 mm, robot model's condim 6) and rolling (ROLL in m, default 0.01 mm as in the engines; the robot model says 0.5 mm);
TWIST=0 leaves only sliding. Tubes are left solid.
"""
import json, os, sys
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from so101.demo_recorder import rotation
from so101.trajectory_data import load_trajectory
DATA, MU, STEP, TWIST = Path('/mnt/dockyard/lego-robot-data/data'), float(os.environ.get('MU', 1.)), 1e-4, os.environ.get('TWIST', '1') == '1'
t = load_trajectory(DATA / 'trajectories' / sys.argv[1]); target = t.command['target_index']
part = json.loads(t.pile.part_bytes[target]); links = json.load(open(DATA / 'robot' / f"robot-{t.doc['robot_sha256']}.json"))['description']['links']
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
yaw = lambda q, q0: np.degrees(2 * np.arctan2(*(lambda w, z: (z, w))(q[0] * q0[0] + q[1:] @ q0[1:], -q[0] * q0[3] + q0[0] * q[3] - q[1] * q0[2] + q[2] * q0[1])))


def parts(shapes):
    for s in shapes:
        kind = s['kind']
        if kind in ('cylinder', 'annular_tube'):
            a = np.linspace(0, 2 * np.pi, 32, endpoint=False); r = s.get('radius_m', s.get('outer_radius_m'))
            v = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(32, z)] for z in (-s['half_length_m'], s['half_length_m'])])
        else: v = CORNERS * s.get('half_extents_m', s.get('size')) if kind == 'box' else np.asarray(s.get('vertices_m', s.get('vertices')), float)
        yield v @ rotation(np.asarray(s['pose']['quat'], float)).T + s['pose']['xyz']


def model(start):
    spec = mujoco.MjSpec(); o = spec.option
    o.timestep, o.cone, o.impratio, o.solver, o.iterations, o.tolerance = STEP, mujoco.mjtCone.mjCONE_ELLIPTIC, 100, mujoco.mjtSolver.mjSOL_NEWTON, 100, 1e-12
    def geom(body, friction, own, other, **k):
        g = body.add_geom(**k); g.friction = [friction, 0, 0]; g.condim = 3; g.solref = [1e-3, 1]; g.contype, g.conaffinity = own, other; return g
    geom(spec.worldbody, 1., 1, 0, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1], pos=[0, 0, -.003])
    b = spec.worldbody.add_body(name='piece', pos=start[:3], quat=start[3:]); b.add_freejoint(); i = part['inertial']
    b.explicitinertial = True; b.mass = i['mass_kg']; b.ipos = i['center_of_mass_m']; b.iquat = i['principal_axes_wxyz']; b.inertia = i['diagonal_kg_m2']
    for k, v in enumerate(parts(part['shapes'])):
        spec.add_mesh(name=f'p{k}', uservert=v.ravel().tolist()); geom(b, .01, 2, 1, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'p{k}')
    for l in (4, 5):
        h = spec.worldbody.add_body(name=f'link{l}'); h.add_freejoint(); h.explicitinertial = True; h.mass = 1e3; h.inertia = [1e3] * 3; h.gravcomp = 1.
        for k, v in enumerate(parts(links[l])):
            spec.add_mesh(name=f'l{l}_{k}', uservert=v.ravel().tolist()); geom(h, MU, 4, 2, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'l{l}_{k}')
            if TWIST: g = h.geoms[-1]; g.condim = 6; g.friction = [MU, 5e-3, float(os.environ.get('ROLL', 1e-5))]
    return spec.compile()


for f in sys.argv[2:]:
    d = np.load(f, allow_pickle=True); touch = int(np.argmax(np.linalg.norm(d['force'][:, :2, :3], axis=2).max(1) > .02)); first = touch - 60
    P, H = d['poses'][:, target], d['hands'][:, 4:6]
    ends = np.flatnonzero(d['phase'][touch:] != 'push'); last = touch + (int(ends[0]) if len(ends) else len(P) - touch) - 1
    m = model(P[first]); w = mujoco.MjData(m); w.qpos[:7] = P[first]; rows = []
    for k in range(first, last):
        a, b = H[k], H[k + 1]; velocity = np.zeros((2, 6))
        for i in range(2):
            qb = b[i, 3:] * np.sign(b[i, 3:] @ a[i, 3:]); u = np.zeros(3); mujoco.mju_subQuat(u, qb, a[i, 3:]); velocity[i] = [*((b[i, :3] - a[i, :3]) / .002), *(u / .002)]
        for s in range(round(.002 / STEP)):
            for i in range(2):  # The hand is where it was, whatever pushes it.
                q = a[i, 3:].copy(); mujoco.mju_quatIntegrate(q, velocity[i, 3:], s * STEP); w.qpos[7 + 7 * i:14 + 7 * i] = [*(a[i, :3] + velocity[i, :3] * s * STEP), *q]; w.qvel[6 + 6 * i:12 + 6 * i] = velocity[i]
            mujoco.mj_step(m, w)
        rows.append(w.qpos[:7].copy())
    rows = np.array(rows); print(f"{sys.argv[1][:9]} hand path of {f.split('/')[-2]}/{f.split('/')[-1]}: touch at {touch}, {last - touch} ticks of pushing")
    for k in (60, 160, 260, 360, 460, 660, 860, 1060, 1460, 1860):
        if k >= len(rows): break
        e, j, z = P[first + 1 + k], rows[k], P[first]
        print(f'   +{k - 60:4d}: engine moved {np.round((e[:2] - z[:2]) * 1e3, 2)} turned {yaw(e[3:], z[3:]):7.2f} | MuJoCo moved {np.round((j[:2] - z[:2]) * 1e3, 2)} turned {yaw(j[3:], z[3:]):7.2f} | apart {np.linalg.norm(e[:3] - j[:3]) * 1e3:.2f} mm', flush=True)
