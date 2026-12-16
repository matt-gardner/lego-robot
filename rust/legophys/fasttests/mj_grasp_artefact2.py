"""MuJoCo artefact check 2: step the captured schedule through DESCEND and record the first jaw<->brick contact
(geom, time, dist, brick displacement) plus gripper site path vs legophys's for the same goals."""
import json, sys
import numpy as np
import mujoco as mj
import legophys

fx = json.load(open(sys.argv[1]))
p = fx["parts"][0]
brick = (f'<body name="brick" pos="{p["xyz"][0]} {p["xyz"][1]} {p["xyz"][2]}"><freejoint/>'
         f'<geom name="bk" type="box" size="0.008 0.008 0.0056" pos="0 0 -0.004" mass="{p["manifest"]["inertial"]["mass_kg"]}"/></body>')
model = mj.MjModel.from_xml_string(fx["compiled"]["xml"].replace("</worldbody>", brick + "</worldbody>", 1))
data = mj.MjData(model)
mj.mj_forward(model, data)
bid, gid = model.body("brick").id, model.body("gripper").id
x0 = data.xpos[bid].copy()
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
tgt = w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
first = None
dev = 0.0
for i, (g, ticks) in enumerate(fx["schedule"][:3]):
    data.ctrl[:6] = g
    w.control(g)
    for k in range(ticks):
        mj.mj_step(model, data)
        w.step(1)
        if k % 20 == 0:
            dev = max(dev, float(np.abs(np.asarray(w.joints()) - data.qpos[:6]).max()))
        if first is None:
            for c in range(data.ncon):
                con = data.contact[c]
                b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
                if bid in (b1, b2) and 0 not in (b1, b2) and con.dist < 0:
                    o = con.geom2 if b1 == bid else con.geom1
                    first = dict(segment=i, tick=k, geom=model.geom(o).name or "geom%d" % o,
                                 body=model.body(model.geom_bodyid[o]).name, dist_mm=con.dist * 1e3,
                                 mj_q=np.round(data.qpos[:6], 4).tolist(), lp_q=np.round(w.joints(), 4).tolist())
print("first MuJoCo jaw-brick contact:", first)
print("max |q_legophys - q_mujoco| during q0/approach/descend (rad):", round(dev, 4))
print("MuJoCo brick moved mm:", np.round((data.xpos[bid] - x0) * 1e3, 3).tolist(),
      " legophys brick moved mm:", np.round((np.asarray(w.poses()[tgt - 1][:3]) - p["xyz"]) * 1e3, 3).tolist())
