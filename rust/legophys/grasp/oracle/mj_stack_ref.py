"""MuJoCo reference (TEST ORACLE ONLY) for stack_place_3003: support drift when the held brick is placed.

The held (top) brick is kinematic: a mocap body replaying, every step, the legophys held-brick pose
recorded with GRASP_TRAJ_OUT=traj.json during transport_settle + place. The support is a free 3003 made of a
wall box and four stud cylinders, resting on a floor plane at TABLE_Z. Reports support xy drift at the
end of the place (the jaws are still closed then, and legophys's drift also happens in the last 2 mm of
descent).
    python mj_stack_ref.py traj.json [--mu 0.5] [--solref 0.002]   (venv with mujoco)"""
import argparse, json
import numpy as np
import mujoco as mj

ap = argparse.ArgumentParser()
ap.add_argument("traj")
ap.add_argument("--mu", type=float, default=0.5)
ap.add_argument("--solref", type=float, default=0.002, help="contact time constant (s)")
ap.add_argument("--stud-h", type=float, default=0.0016)
ap.add_argument("--underside", choices=["hollow", "flat"], default="hollow")
ap.add_argument("--tube-r", type=float, default=0.0032555)
a = ap.parse_args()
T = json.load(open(a.traj))
lo, hi = (np.asarray(v) for v in T["bounds_m"])
top = hi[2] - 0.0016
half = (hi[:2] - lo[:2]) / 2
wall = f'size="{half[0]} {half[1]} {(top - lo[2]) / 2}" pos="0 0 {(top + lo[2]) / 2}"'
studs = "".join(f'<geom type="cylinder" size="0.0024 {a.stud_h / 2}" pos="{sx} {sy} {top + a.stud_h / 2}" mass="0"/>'
                for sx in (-0.004, 0.004) for sy in (-0.004, 0.004))
sp = T["support_spawn"]
# Top brick underside as moulded: four 1.2 mm walls, a 1.0 mm top plate and the central tube (solid
# cylinder r = 3.2555 mm; the studs are all outside it, so the bore does not matter).
H = top - lo[2]
wt, pt, rt = 0.0012, 0.001, a.tube_r
hollow = (f'<geom type="box" size="{half[0]} {half[1]} {pt / 2}" pos="0 0 {top - pt / 2}"/>'
          + "".join(f'<geom type="box" size="{half[0]} {wt / 2} {H / 2}" pos="0 {s * (half[1] - wt / 2)} {lo[2] + H / 2}"/>' for s in (-1, 1))
          + "".join(f'<geom type="box" size="{wt / 2} {half[1]} {H / 2}" pos="{s * (half[0] - wt / 2)} 0 {lo[2] + H / 2}"/>' for s in (-1, 1))
          + f'<geom type="cylinder" size="{rt} {(H - pt) / 2}" pos="0 0 {lo[2] + (H - pt) / 2}"/>')
top_geom = hollow if a.underside == "hollow" else f'<geom type="box" {wall}/>'
qz = np.radians(T["yaw_deg"]) / 2
xml = f"""<mujoco><option timestep="{T['dt']}" cone="elliptic"/>
<default><geom friction="{a.mu} 5e-3 5e-4" condim="6" solref="{a.solref} 1"/></default>
<worldbody><geom type="plane" size="1 1 0.1" pos="0 0 {T['table_z']}"/>
<body name="support" pos="{sp[0]} {sp[1]} {sp[2]}" quat="{np.cos(qz)} 0 0 {np.sin(qz)}"><freejoint/>
 <geom type="box" {wall} mass="{T['mass_kg']}"/>{studs}</body>
<body name="top" mocap="true" pos="0 0 1">{top_geom}</body>
</worldbody></mujoco>"""
m = mj.MjModel.from_xml_string(xml)
d = mj.MjData(m)
sid = m.body("support").id
ph, poses = T["phase"], np.asarray(T["target_pose"])
idx = [i for i, p in enumerate(ph) if p in ("transport_settle", "place")]
for _ in range(1000):  # settle the support alone first
    mj.mj_step(m, d)
s0 = d.xpos[sid].copy()
spawn_off = float(np.linalg.norm(s0[:2] - np.asarray(sp[:2])) * 1e3)
track = []
for k, i in enumerate(idx):
    d.mocap_pos[0], d.mocap_quat[0] = poses[i, :3], poses[i, 3:7]
    mj.mj_step(m, d)
    if k % 200 == 0 or k == len(idx) - 1:
        track.append((round(T["t"][i], 3), round(float(np.linalg.norm(d.xpos[sid][:2] - s0[:2]) * 1e3), 4)))
out = {"record_kind": "MUJOCO_ORACLE_TEST_ONLY", "mujoco": mj.__version__, "mu": a.mu, "solref_s": a.solref,
       "underside": a.underside, "tube_r_m": a.tube_r, "top_final_z_rel_mm": float((d.mocap_pos[0][2] - d.xpos[sid][2]) * 1e3),
       "support_settle_offset_mm": spawn_off,
       "support_drift_end_of_place_mm": float(np.linalg.norm(d.xpos[sid][:2] - s0[:2]) * 1e3),
       "max_penetration_mm": float(max([-c.dist for c in d.contact[:d.ncon]] + [0.]) * 1e3), "track": track[-8:]}
print(json.dumps(out))
