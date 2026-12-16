"""MuJoCo reference (TEST ORACLE ONLY) for the grasp fixtures: the same SO-101 MJCF + a 3003 as a box free body,
the captured control() schedule as position-actuator ctrl, mj_step dynamics. Reports brick slip in the gripper
(link-4) frame over settle/lift/hold, lift, and jaw contact normal forces, for comparison with legophys.
    python mj_grasp_ref.py fixtures/grasp_3003_0p2_0p05.json   (venv with mujoco)"""
import json, sys
import numpy as np
import mujoco as mj

fx = json.load(open(sys.argv[1]))
xml = fx["compiled"]["xml"]
p = fx["parts"][0]
m = p["manifest"]
mass = m["inertial"]["mass_kg"]
# 3003 collision bounds (body frame): x,y +-8 mm, z -9.6..+1.6 mm -> box half (8, 8, 5.6) mm centred at z -4.0 mm
brick = (f'<body name="brick" pos="{p["xyz"][0]} {p["xyz"][1]} {p["xyz"][2]}"><freejoint/>'
         f'<geom type="box" size="0.008 0.008 0.0056" pos="0 0 -0.004" mass="{mass}" friction="0.5 5e-3 5e-4" '
         f'condim="6"/></body>')
has_floor = 'type="plane"' in xml
floor = '' if has_floor else '<geom name="ft_floor" type="plane" size="1 1 0.1" pos="0 0 -0.003"/>'
xml = xml.replace("</worldbody>", floor + brick + "</worldbody>", 1)
model = mj.MjModel.from_xml_string(xml)
data = mj.MjData(model)
mj.mj_forward(model, data)
bid = model.body("brick").id
gid = model.body("gripper").id
names = ["q0", "approach", "descend", "close", "settle", "lift", "hold"]


def rel():
    R = data.xmat[gid].reshape(3, 3)
    return R.T @ (data.xpos[bid] - data.xpos[gid])


anchor, worst, when, z0 = None, 0.0, None, float(data.xpos[bid][2])
nmax = 0.0
per_phase = {}
# Artefact check (mj_grasp_artefact2.py): MuJoCo's servo path from q0 differs from legophys's (up to 1.07 rad
# mid-transient) and its fixed-jaw tip sweeps through the brick during DESCEND. Not a contact artefact but a
# trajectory difference, so start MuJoCo AT the descend pose (static clearance >= 1.0 mm) and run close onward.
data.qpos[:6] = fx["schedule"][2][0]
data.qvel[:] = 0
mj.mj_forward(model, data)
z0 = float(data.xpos[bid][2])
for i, (g, ticks) in enumerate(fx["schedule"]):
    nm = names[i] if i < len(names) else "x"
    if i < 3:
        continue
    data.ctrl[:6] = g
    for k in range(ticks):
        mj.mj_step(model, data)
        if nm in ("settle", "lift", "hold") and k % 10 == 0:
            r = rel()
            anchor = r if anchor is None else anchor
            d = float(np.linalg.norm(r - anchor))
            if d > worst:
                worst, when = d, (round(float(data.time), 4), nm)
            per_phase[nm] = max(per_phase.get(nm, 0.0), d * 1e3)
    if nm == "lift":
        f6 = np.zeros(6)
        for c in range(data.ncon):
            con = data.contact[c]
            if bid in (model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]):
                mj.mj_contactForce(model, data, c, f6)
                nmax = max(nmax, abs(f6[0]))
print(json.dumps({"fixture": sys.argv[1], "mujoco": mj.__version__, "floor_added": not has_floor,
                  "slip_mm": worst * 1e3, "worst_at": when, "slip_mm_cum_by_phase": per_phase, "lift_mm": (float(data.xpos[bid][2]) - z0) * 1e3,
                  "max_brick_contact_normal_N_end_lift": nmax}))
