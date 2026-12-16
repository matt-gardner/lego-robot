"""MuJoCo artefact check for the grasp reference: at the captured DESCEND joint goal (brick at its table pose),
compare jaw<->brick distances in MuJoCo (mj_forward contact.dist, margin 0) with legophys current_arm_contacts.
Also sweeps brick sizes to separate a brick-model error from jaw-geometry differences."""
import json, sys
import numpy as np
import mujoco as mj
import legophys

fx = json.load(open(sys.argv[1]))
p = fx["parts"][0]
q_desc = fx["schedule"][2][0]
xml0 = fx["compiled"]["xml"]


def mj_dist(half=(0.008, 0.008, 0.0056)):
    brick = (f'<body name="brick" pos="{p["xyz"][0]} {p["xyz"][1]} {p["xyz"][2]}"><freejoint/>'
             f'<geom name="bk" type="box" size="{half[0]} {half[1]} {half[2]}" pos="0 0 -0.004" margin="0.003"/></body>')
    model = mj.MjModel.from_xml_string(xml0.replace("</worldbody>", brick + "</worldbody>", 1))
    data = mj.MjData(model)
    data.qpos[:6] = q_desc
    mj.mj_forward(model, data)
    bid = model.body("brick").id
    out = []
    for c in range(data.ncon):
        con = data.contact[c]
        b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
        if bid in (b1, b2) and 0 not in (b1, b2):
            other = con.geom2 if b1 == bid else con.geom1
            out.append((model.geom(other).name or "geom%d" % other, model.body(model.geom_bodyid[other]).name,
                        round(con.dist * 1e3, 3)))
    return sorted(out, key=lambda r: r[2])


print("MuJoCo, 3003 box 16x16x11.2:", mj_dist()[:6])
print("MuJoCo, box shrunk 0.5 mm per side:", mj_dist((0.0075, 0.0075, 0.0056))[:4])
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
w.control(q_desc)
for _ in range(60):
    w.step(100)
print("legophys joints err", np.round(np.asarray(w.joints()) - q_desc, 5).tolist())
print("legophys brick xyz", np.round(w.poses()[0][:3], 5).tolist(), "start", np.round(p["xyz"], 5).tolist())
print("legophys current_arm_contacts (link, body, gap mm):",
      sorted([(l, b, round(g * 1e3, 3)) for l, b, g in w.current_arm_contacts()], key=lambda r: r[2])[:6])
