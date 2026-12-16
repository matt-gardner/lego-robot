"""Debug: MuJoCo grasp reference - who touches the brick after close, and gripper/brick positions."""
import json, sys
import numpy as np
import mujoco as mj
sys.argv = sys.argv[:2]
exec(open("mj_grasp_ref.py").read().split("anchor, worst")[0])
for i, (g, ticks) in enumerate(fx["schedule"][:5]):
    data.ctrl[:6] = g
    for k in range(ticks):
        mj.mj_step(model, data)
    tch = set()
    for c in range(data.ncon):
        con = data.contact[c]
        b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
        if bid in (b1, b2):
            tch.add((model.body(b1).name, model.body(b2).name, model.geom(con.geom1).name, model.geom(con.geom2).name, round(con.dist * 1e3, 3)))
    print(names[i], "q", np.round(data.qpos[:6], 3).tolist(), "goal", np.round(g, 3).tolist(),
          "site", np.round(data.site_xpos[model.site("grasp").id], 4).tolist(), "brick", np.round(data.xpos[bid], 4).tolist())
    print("   brick contacts", sorted(tch)[:8])
print("geom contype/conaffinity gripper:", [(model.geom(g).name, model.geom_contype[g], model.geom_conaffinity[g])
      for g in range(model.ngeom) if model.geom_bodyid[g] in (gid, model.body("moving_jaw_so101_v1").id) and model.geom_group[g] == 3][:8])
