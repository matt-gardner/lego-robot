"""MuJoCo TEST ORACLE for the stack_press m13 close transient (coordinator: pan peak + pan impulse during the gripper
close, compared with legophys within a band justified by the contact-model difference).

Model: the fixture's own compiled MJCF (robot, measured STS3215 servo class, gripper forcerange, <custom> slew and
dead zone) + a table plane at TABLE_Z (friction 1, the legophys static friction) + each fixture part as a free body
built from its manifest collision shapes (boxes, cylinders; annular_tube -> solid cylinder of the outer radius: the
tube sits inside the walls and never meets the jaws or changes the table support) with the manifest inertial
(mass, COM, principal axes, diagonal) and friction 0.5 (the jaw geoms' priority-1 class friction 1 governs jaw pairs,
as in legophys). Member jitter as stack_press_ens (seeded normal, SIGMA).

Servo law like-for-like with legophys (as servo_step_ref.py): ctrl = firmware target slewed toward the goal at
<= max_target_velocity, dead zone -> ctrl = q. Schedule segments replayed with their tick counts at the MJCF timestep.

Reports for the close segment (3): peak |pan qvel| (and the finite-difference peak per 0.5 ms tick like
stack_joint_speed.py), pan displacement range, integral of the pan constraint torque (contacts' generalized force on
the pan joint) and of the pan actuator torque.
usage: stack_close_oracle.py FIXTURE MEMBER [SIGMA=1e-6]"""
import json, os, sys
import numpy as np
import mujoco as mj

TABLE_Z = -0.003
fx = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", sys.argv[1])))
k = int(sys.argv[2]); SIG = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
parts = fx["parts"]
if k:
    rng = np.random.default_rng(k)
    for p in parts: p["xyz"] = (np.asarray(p["xyz"], float) + rng.normal(0, SIG, 3)).tolist()
q_ = lambda v: " ".join(f"{float(x):.9g}" for x in v)
bodies = [f'<geom name="oracle_table" type="plane" size="1 1 0.01" pos="0 0 {TABLE_Z}" friction="1 0.005 0.0001"/>']
for i, p in enumerate(parts):
    m = p["manifest"]; inr = m["inertial"]
    g = []
    for s in m["shapes"]:
        pos, quat = s["pose"]["xyz"], s["pose"]["quat"]
        if s["kind"] == "box":
            g.append(f'<geom type="box" size="{q_(s["half_extents_m"])}" pos="{q_(pos)}" quat="{q_(quat)}" friction="0.5 0.005 0.0001"/>')
        elif s["kind"] in ("cylinder", "annular_tube"):
            r = s["radius_m"] if s["kind"] == "cylinder" else s["outer_radius_m"]
            g.append(f'<geom type="cylinder" size="{r} {s["half_length_m"]}" pos="{q_(pos)}" quat="{q_(quat)}" friction="0.5 0.005 0.0001"/>')
        else:
            raise SystemExit(f"unsupported shape {s['kind']}")
    bodies.append(f'<body name="part{i}" pos="{q_(p["xyz"])}" quat="{q_(p["wxyz"])}"><freejoint/>'
                  f'<inertial pos="{q_(inr["center_of_mass_m"])}" quat="{q_(inr["principal_axes_wxyz"])}" mass="{inr["mass_kg"]}" '
                  f'diaginertia="{q_(inr["diagonal_kg_m2"])}"/>' + "".join(g) + "</body>")
xml = fx["compiled"]["xml"]
i = xml.rindex("</worldbody>")
xml = xml[:i] + "".join(bodies) + xml[i:]
model = mj.MjModel.from_xml_string(xml)
data = mj.MjData(model)


def numeric(name):
    j = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, name)
    return float(model.numeric_data[model.numeric_adr[j]]) if j >= 0 else 0.0


DB, VMAX = numeric("legophys_servo_deadband_rad"), numeric("legophys_servo_max_target_velocity_rad_s")
h = model.opt.timestep
data.qpos[:6] = fx["schedule"][0][0]; data.ctrl[:6] = fx["schedule"][0][0]
mj.mj_forward(model, data)
s = np.asarray(data.qpos[:6], float).copy()
out = {}
for si, (goal, n) in enumerate(fx["schedule"][:5]):
    rec = []
    for _ in range(int(n)):
        q = data.qpos[:6].copy()
        s = s + np.clip(np.asarray(goal) - s, -VMAX * h, VMAX * h) if VMAX > 0 else np.asarray(goal, float)
        data.ctrl[:6] = np.where(np.abs(s - q) <= DB, q, s) if DB > 0 else s
        mj.mj_step(model, data)
        rec.append((data.qpos[0], data.qvel[0], data.qfrc_constraint[0], data.actuator_force[0], data.qpos[5]))
    out[si] = np.asarray(rec)
c = out[3]
fd = np.abs(np.diff(np.r_[out[2][-1, 0], c[:, 0]])) / h
print("MuJoCo", mj.__version__, "dt", h, "deadband", DB, "slew", VMAX, "cone", model.opt.cone)
print(f"close segment: peak |pan qvel| {np.abs(c[:,1]).max():.4f} rad/s, finite-diff peak {fd.max():.4f} rad/s, "
      f"pan range {np.ptp(c[:,0])*1e3:.4f} mrad")
print(f"  integral pan constraint torque {c[:,2].sum()*h*1e6:.3f} uN m s (abs {np.abs(c[:,2]).sum()*h*1e6:.3f}), "
      f"integral pan actuator torque {c[:,3].sum()*h*1e6:.3f} uN m s (abs {np.abs(c[:,3]).sum()*h*1e6:.3f})")
print(f"  gripper q start/end {c[0,4]:.4f} -> {c[-1,4]:.4f}")
np.save(os.environ.get("ORACLE_OUT", "/tmp/m13_close_oracle.npy"), c)
