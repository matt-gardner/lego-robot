"""Render a pile trajectory .npz (rapier_poses / legophys_poses [T,N,7] xyz+wxyz, manifest_paths, times_s)
to RGB frames with MuJoCo (offscreen, OSMesa). Catalog parts are drawn from their manifest collision
shapes (box / cylinder / convex_hull mesh / annular_tube as its outer cylinder). The moving body
(largest *_last5s_net_mm, or --body) is red; others grey. Output: FRAMES.npz (uint8 [T,H,W,3] per engine).
usage: MUJOCO_GL=osmesa python traj_frames.py TRAJ.npz FRAMES.npz [--body I] [--size 640x480] [--focus]"""
import argparse, json
import numpy as np
import mujoco

ap = argparse.ArgumentParser()
ap.add_argument("traj"); ap.add_argument("out")
ap.add_argument("--body", type=int, default=-1)
ap.add_argument("--size", default="640x480")
ap.add_argument("--focus", action="store_true", help="aim the camera at the moving body (fixed over time)")
a = ap.parse_args()
W, H = map(int, a.size.split("x"))
d = np.load(a.traj, allow_pickle=True)
engines = [k[:-6] for k in d.files if k.endswith("_poses")]
paths = [str(p) for p in d["manifest_paths"]]
mover = a.body
if mover < 0:
    nets = [d[f"{e}_last5s_net_mm"] for e in engines if f"{e}_last5s_net_mm" in d.files]
    mover = int(np.argmax(np.max(nets, axis=0))) if nets else 0

def q(v):
    return " ".join(f"{x:.9g}" for x in np.ravel(v))

assets, bodies, cache = [], [], {}
for i, p in enumerate(paths):
    if p not in cache:
        cache[p] = json.load(open(p))["shapes"]
    rgba = "0.85 0.1 0.1 1" if i == mover else "0.72 0.72 0.75 1"
    geoms = []
    for k, s in enumerate(cache[p]):
        pos, quat = q(s["pose"]["xyz"]), q(s["pose"]["quat"])
        if s["kind"] == "box":
            geoms.append(f'<geom type="box" size="{q(s["half_extents_m"])}" pos="{pos}" quat="{quat}" rgba="{rgba}"/>')
        elif s["kind"] == "cylinder":
            geoms.append(f'<geom type="cylinder" size="{s["radius_m"]} {s["half_length_m"]}" pos="{pos}" quat="{quat}" rgba="{rgba}"/>')
        elif s["kind"] == "annular_tube":
            geoms.append(f'<geom type="cylinder" size="{s["outer_radius_m"]} {s["half_length_m"]}" pos="{pos}" quat="{quat}" rgba="{rgba}"/>')
        elif s["kind"] == "convex_hull":
            name = f"m{i}_{k}"
            assets.append(f'<mesh name="{name}" vertex="{q(s["vertices_m"])}"/>')
            geoms.append(f'<geom type="mesh" mesh="{name}" pos="{pos}" quat="{quat}" rgba="{rgba}"/>')
    bodies.append(f'<body name="b{i}" mocap="true">{"".join(geoms)}</body>')
rim = ""
if "rim_boxes" in d.files:
    for c, h in json.loads(str(d["rim_boxes"])):
        rim += f'<geom type="box" pos="{q(c)}" size="{q(h)}" rgba="0.45 0.35 0.25 1"/>'
xml = f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="2048"/></visual>
<asset>{"".join(assets)}<texture name="g" type="2d" builtin="checker" rgb1="0.93 0.93 0.9" rgb2="0.85 0.85 0.82" width="256" height="256"/>
<material name="t" texture="g" texrepeat="40 40"/></asset>
<worldbody><light pos="0 0 1.0" dir="0 0 -1" diffuse="0.8 0.8 0.8"/><light pos="0.3 -0.3 0.6" dir="-0.4 0.4 -1" diffuse="0.4 0.4 0.4"/>
<geom type="box" pos="0 0 -0.013" size="0.4 0.4 0.01" material="t"/>{rim}{"".join(bodies)}</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
dd = mujoco.MjData(m)
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
P0 = d[f"{engines[0]}_poses"][0]
if a.focus:
    cam.lookat[:] = P0[mover, :3]; cam.distance = 0.12
else:
    lo, hi = P0[:, :3].min(0), P0[:, :3].max(0)
    cam.lookat[:] = (lo + hi) / 2; cam.distance = max(0.15, 1.6 * float(np.linalg.norm(hi - lo)))
cam.azimuth, cam.elevation = 135.0, -35.0
# Stream frames to OUT.raw/<engine>.rgb (+ meta.json) for the numpy-free assembler; no in-memory stack.
import os
raw = a.out[:-4] + ".raw" if a.out.endswith(".npz") else a.out + ".raw"
os.makedirs(raw, exist_ok=True)
counts = {}
for e in engines:
    P = d[f"{e}_poses"]
    with open(os.path.join(raw, f"{e}.rgb"), "wb") as f:
        for t in range(len(P)):
            dd.mocap_pos[:] = P[t, :, :3]; dd.mocap_quat[:] = P[t, :, 3:7]
            mujoco.mj_forward(m, dd)
            r.update_scene(dd, camera=cam)
            f.write(np.ascontiguousarray(r.render()).tobytes())
    counts[e] = int(len(P))
    print(e, len(P), "frames", W, "x", H, "mover", mover, flush=True)
json.dump({"engines": engines, "W": W, "H": H, "T": counts,
           "times_s": [float(x) for x in d["times_s"]], "mover": mover}, open(os.path.join(raw, "meta.json"), "w"))
