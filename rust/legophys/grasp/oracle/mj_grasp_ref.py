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
# Brick = its wall box (collision bounds without the 1.6 mm studs, so tip spheres above the wall top find no
# geometry, as on the catalog brick); orientation as captured.
import legophys
_lo, _hi = (np.asarray(v) for v in legophys.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 1], wxyz=[1, 0, 0, 0])
            .body_mass_properties()[0]["collision_bounds_m"])
_top = _hi[2] - 0.0016
_half = [(_hi[0] - _lo[0]) / 2, (_hi[1] - _lo[1]) / 2, (_top - _lo[2]) / 2]
_ctr = [(_hi[0] + _lo[0]) / 2, (_hi[1] + _lo[1]) / 2, (_top + _lo[2]) / 2]
MU = float(__import__("os").environ.get("MJ_BRICK_MU", "0.5"))
q = p["wxyz"]
if __import__("os").environ.get("MJ_BRICK_FROM"):  # start from the legophys settled pose (grasp_stress report)
    _ts = json.load(open(__import__("os").environ["MJ_BRICK_FROM"]))["target_settled"]
    p = dict(p, xyz=_ts["xyz_m"]); q = _ts["wxyz"]
brick = (f'<body name="brick" pos="{p["xyz"][0]} {p["xyz"][1]} {p["xyz"][2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint/>'
         f'<geom type="box" size="{_half[0]} {_half[1]} {_half[2]}" pos="{_ctr[0]} {_ctr[1]} {_ctr[2]}" mass="{mass}" '
         f'friction="{MU} 5e-3 5e-4" condim="6"/></body>')
has_floor = 'type="plane"' in xml
floor = '' if has_floor else '<geom name="ft_floor" type="plane" size="1 1 0.1" pos="0 0 -0.003"/>'
for sb in fx.get("static_boxes", []):
    c, h, qq = sb["center"], sb["half"], sb["wxyz"]
    floor += (f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" '
              f'quat="{qq[0]} {qq[1]} {qq[2]} {qq[3]}" friction="{MU} 5e-3 5e-4"/>')
xml = xml.replace("</worldbody>", floor + brick + "</worldbody>", 1)
model = mj.MjModel.from_xml_string(xml)
if __import__("os").environ.get("MJ_CONDIM"):
    model.geom_condim[:] = int(__import__("os").environ["MJ_CONDIM"])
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
S = fx["schedule"]
CLOSE = __import__("os").environ.get("MJ_CLOSE")


def phase(i):
    return {3: "close", 4: "settle"}.get(i, "hold" if i == len(S) - 1 else "lift")


def jaw_normals():
    """Normal force (N) on the brick per arm body (gripper / moving jaw), all contacts summed."""
    out = {}
    f6 = np.zeros(6)
    for c in range(data.ncon):
        con = data.contact[c]
        b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
        if bid not in (b1, b2):
            continue
        other = model.body(b2 if b1 == bid else b1).name
        mj.mj_contactForce(model, data, c, f6)
        out[other] = out.get(other, 0.0) + abs(f6[0])
    return {k: round(v, 4) for k, v in out.items()}


settle_normals = None
for i, (g, ticks) in enumerate(S):
    if i < 3:
        continue
    nm = phase(i)
    g = list(g)
    if CLOSE is not None:
        g[5] = float(CLOSE)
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
    if nm == "settle":
        settle_normals = jaw_normals()
    if nm == "lift":
        nmax = max([nmax] + list(jaw_normals().values()))
print(json.dumps({"fixture": sys.argv[1], "mujoco": mj.__version__, "brick_mu": MU, "close_override": CLOSE,
                  "slip_mm": worst * 1e3, "worst_at": when, "slip_mm_cum_by_phase": per_phase,
                  "lift_mm": (float(data.xpos[bid][2]) - z0) * 1e3, "settle_normal_N": settle_normals,
                  "max_brick_contact_normal_N_lift": nmax}))
