"""MuJoCo reference (TEST ORACLE ONLY) for the grasp fixtures with the REAL JAW HULLS as the jaw collision.

    python mj_grasp_hull_ref.py FIXTURE.json HULLS.json [OUT.json]   (venv with mujoco >= 3.2, MjSpec)

Same procedure as mj_grasp_ref.py (SO-101 MJCF + a 3003 box free body, the captured control() schedule as
position-actuator ctrl, start AT the descend pose, slip of the brick in the gripper (link-4) frame over
settle/lift/hold), but the MJCF's jaw collision is replaced exactly as robot/apply_jaw_hulls.py does for legophys:
for each link in HULLS.json the MJCF collision geoms at the listed leaf indices (collision geoms of the link and its
welded children, in model order = description.links order, asserted by type and position) get contype=conaffinity=0
(kept for inertia/visuals: collision-only change), and every hull is added to the link body as a convex mesh geom
(link frame, m) with the dropped geoms' contact parameters (friction, condim, solref, solimp, margin) and zero mass.
MuJoCo collides meshes through their convex hull, which is what the hulls are.
"""
import json, sys
import numpy as np
import mujoco as mj

fx = json.load(open(sys.argv[1]))
H = {k: v for k, v in json.load(open(sys.argv[2])).items() if not k.startswith("_")}
out = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
desc_hull = json.loads(fx["compiled"]["description"])     # links as given to legophys (for the leaf assertions)

xml = fx["compiled"]["xml"]
p = fx["parts"][0]
mass = p["manifest"]["inertial"]["mass_kg"]
has_floor = 'type="plane"' in xml
floor = '' if has_floor else '<geom name="ft_floor" type="plane" size="1 1 0.1" pos="0 0 -0.003"/>'
brick = (f'<body name="brick" pos="{p["xyz"][0]} {p["xyz"][1]} {p["xyz"][2]}"><freejoint/>'
         f'<geom type="box" size="0.008 0.008 0.0056" pos="0 0 -0.004" mass="{mass}" friction="0.5 5e-3 5e-4" '
         f'condim="6"/></body>')
xml = xml.replace("</worldbody>", floor + brick + "</worldbody>", 1)

# 1) identify the dropped MJCF geoms (model order of each link's collision geoms) on the plain model
base = mj.MjModel.from_xml_string(xml)
bd = mj.MjData(base); mj.mj_forward(base, bd)
arm = [int(b) for b in base.jnt_bodyid[:6]]


def link_of(b):
    while b not in arm and b != 0:
        b = int(base.body_parentid[b])
    return arm.index(b) if b in arm else None


KIND = {2: "sphere", 3: "capsule", 6: "box", 7: "mesh"}
drop_names, contact = {}, {}
for key, o in H.items():
    li = int(key)
    gs = [g for g in range(base.ngeom) if link_of(int(base.geom_bodyid[g])) == li and (base.geom_contype[g] or base.geom_conaffinity[g])]
    Rl, pl = bd.xmat[arm[li]].reshape(3, 3), bd.xpos[arm[li]]
    for k in o["drop"]:
        g = gs[k]
        pos = Rl.T @ (bd.geom_xpos[g] - pl)
        if KIND.get(int(base.geom_type[g])) is None:
            raise SystemExit(f"link {li} leaf {k}: unexpected geom type {int(base.geom_type[g])}")
        contact.setdefault(li, dict(friction=base.geom_friction[g].copy(), condim=int(base.geom_condim[g]),
                                    solref=base.geom_solref[g].copy(), solimp=base.geom_solimp[g].copy(),
                                    margin=float(base.geom_margin[g])))
        drop_names.setdefault(li, []).append((g, pos))

# 2) edit through MjSpec: disable dropped geoms, add the hulls
spec = mj.MjSpec.from_string(xml)
geoms = list(spec.geoms) if hasattr(spec, "geoms") else None
assert geoms is not None and len(geoms) == base.ngeom, "MjSpec geom order must match the model"
for li, lst in drop_names.items():
    for g, _ in lst:
        geoms[g].contype = 0
        geoms[g].conaffinity = 0
n_hulls = 0
for key, o in H.items():
    li = int(key)
    body = spec.body(base.body(arm[li]).name)
    c = contact[li]
    for j, verts in enumerate(o["hulls"]):
        name = f"jawhull_{li}_{j}"
        mesh = spec.add_mesh()
        mesh.name = name
        mesh.uservert = np.asarray(verts, float).ravel().tolist()
        g = body.add_geom()
        g.type = mj.mjtGeom.mjGEOM_MESH
        g.meshname = name
        g.friction = c["friction"]; g.condim = c["condim"]; g.solref = c["solref"]; g.solimp = c["solimp"]
        g.margin = c["margin"]; g.mass = 0.0; g.group = 3
        n_hulls += 1
model = spec.compile()
# MuJoCo 3.17: multi-point convex-convex collision (multiccd) is ON unless mjDSBL_MULTICCD is set; record it.
multiccd_on = not (model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_MULTICCD))
assert multiccd_on, "a flat face-on-face jaw grip needs multi-point convex contacts"
assert np.allclose(model.body_mass[:base.nbody], base.body_mass, rtol=0, atol=1e-12), "hulls must not change link masses"
data = mj.MjData(model)

bid = model.body("brick").id
gid = model.body("gripper").id
names = ["q0", "approach", "descend", "close", "settle", "lift", "hold"]


def rel():
    R = data.xmat[gid].reshape(3, 3)
    return R.T @ (data.xpos[bid] - data.xpos[gid])


data.qpos[:6] = fx["schedule"][2][0]
data.qvel[:] = 0
mj.mj_forward(model, data)
z0 = float(data.xpos[bid][2])
anchor, worst, when, per_phase, nmax = None, 0.0, None, {}, 0.0
hull_geoms = set(range(base.ngeom, model.ngeom)) - {model.geom("ft_floor").id if not has_floor else -1}
jaw_hull_contacts = 0
trace = []
for i, (g, ticks) in enumerate(fx["schedule"]):
    nm = names[i] if i < len(names) else "x"
    if i < 3:
        continue
    data.ctrl[:6] = g
    for k in range(ticks):
        mj.mj_step(model, data)
        if "--trace" in sys.argv and nm in ("close", "settle", "lift", "hold") and k % 100 == 0:
            cs = [data.contact[ci] for ci in range(data.ncon) if bid in (model.geom_bodyid[data.contact[ci].geom1], model.geom_bodyid[data.contact[ci].geom2])]
            jaw = [c for c in cs if c.geom1 in hull_geoms or c.geom2 in hull_geoms]
            Rb = data.xmat[bid].reshape(3, 3); Rg = data.xmat[gid].reshape(3, 3)
            tilt = float(np.degrees(np.arccos(np.clip((np.trace(Rg.T @ Rb) - 1) / 2, -1, 1))))
            trace.append({"t": round(float(data.time), 3), "phase": nm, "n_contacts_brick": len(cs), "n_on_hulls": len(jaw),
                          "min_dist_mm": round(min([c.dist for c in cs], default=0.) * 1e3, 4),
                          "rel_mm": (rel() * 1e3).round(3).tolist(), "rel_rot_deg": round(tilt, 2)})
        if nm in ("settle", "lift", "hold") and k % 10 == 0:
            r = rel()
            anchor = r if anchor is None else anchor
            dd = float(np.linalg.norm(r - anchor))
            if dd > worst:
                worst, when = dd, (round(float(data.time), 4), nm)
            per_phase[nm] = max(per_phase.get(nm, 0.0), dd * 1e3)
    if nm == "lift":
        f6 = np.zeros(6)
        for ci in range(data.ncon):
            con = data.contact[ci]
            if bid in (model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]):
                mj.mj_contactForce(model, data, ci, f6)
                nmax = max(nmax, abs(f6[0]))
                if con.geom1 in hull_geoms or con.geom2 in hull_geoms:
                    jaw_hull_contacts += 1
res = {"fixture": sys.argv[1], "hulls": sys.argv[2], "mujoco": mj.__version__, "n_hull_geoms": n_hulls,
       "multiccd": multiccd_on,
       "dropped_geoms": {str(li): [int(g) for g, _ in lst] for li, lst in drop_names.items()},
       "slip_mm": worst * 1e3, "worst_at": when, "slip_mm_cum_by_phase": per_phase,
       "lift_mm": (float(data.xpos[bid][2]) - z0) * 1e3, "max_brick_contact_normal_N_end_lift": nmax,
       "brick_contacts_on_jaw_hulls_end_lift": jaw_hull_contacts, "trace": trace}
print(json.dumps(res))
if out:
    json.dump(res, open(out, "w"), indent=1)
