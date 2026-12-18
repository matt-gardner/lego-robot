"""Render a pp_record.py npz with MuJoCo as a kinematics/raster utility only (no MuJoCo dynamics): the SO-101 visual
meshes from A's stack_place fixture MJCF posed with the engine's joint angles; every pile part as a mocap body built
from its manifest collision shapes; the rim as static boxes. Magenta box = target brick (tracked), green box = goal.
usage: MUJOCO_GL=egl pp_render.py RUN.npz RAW_DIR [--size 960x720] [--frames a:b]"""
import colorsys, hashlib, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pile_pick import quat_rot

# Arm visual meshes: the compiled MJCF stored in the stack_place fixture (same MJCF as the robot file).
FX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fasttests", "fixtures", "stack_place_3003_press.json")


def main(npz, raw, size, cam_cfg):
    import mujoco
    d = np.load(npz, allow_pickle=True)
    W, H = map(int, size.split("x"))
    texts = json.loads(str(d["texts"])); T = int(d["target"]); rim = json.loads(str(d["rim"]))
    q = lambda v: " ".join(f"{x:.9g}" for x in np.ravel(v))
    assets, bodies, lo, hi = [], [], {}, {}
    for i, t in enumerate(texts):
        man = json.loads(t)
        hsh = int(hashlib.md5(man.get("part_id", str(i)).encode()).hexdigest()[:6], 16)
        r, g, b = colorsys.hsv_to_rgb((hsh % 360) / 360, 0.45, 0.85)
        _tint = {int(x) for x in os.environ.get("TINT", "").split(",") if x}
        rgba = "0.9 0.1 0.1 1" if (i == T and not os.environ.get("NO_BOX")) else ("1.0 0.55 0.0 1" if i in _tint else f"{r:.3f} {g:.3f} {b:.3f} 1")
        geoms, pts = [], []
        for k, s in enumerate(man["shapes"]):
            pos, quat = np.asarray(s["pose"]["xyz"], float), np.asarray(s["pose"]["quat"], float)
            Rk = quat_rot(quat)
            if s["kind"] == "box":
                he = np.asarray(s["half_extents_m"], float)
                geoms.append(f'<geom type="box" size="{q(he)}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ (he * np.array(c)) for c in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
            elif s["kind"] in ("cylinder", "annular_tube"):
                rr = s["radius_m"] if s["kind"] == "cylinder" else s["outer_radius_m"]; hl = s["half_length_m"]
                geoms.append(f'<geom type="cylinder" size="{rr} {hl}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ np.array([x, y, z]) for x in (-rr, rr) for y in (-rr, rr) for z in (-hl, hl)]
            elif s["kind"] == "convex_hull":
                name = f"m{i}_{k}"
                V = np.asarray(s["vertices_m"], float).reshape(-1, 3)
                assets.append(f'<mesh name="{name}" vertex="{q(V)}"/>')
                geoms.append(f'<geom type="mesh" mesh="{name}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ v for v in V]
        pts = np.asarray(pts); lo[i], hi[i] = pts.min(0), pts.max(0)
        bodies.append(f'<body name="brick{i}" mocap="true">{"".join(geoms)}</body>')
    for k, rb in enumerate(rim):
        c, h = rb[0], rb[1]; rq = rb[2] if len(rb) > 2 else [1, 0, 0, 0]
        bodies.append(f'<geom name="rim{k}" type="box" size="{q(h)}" pos="{q(c)}" quat="{q(rq)}" rgba="0.55 0.5 0.45 1" contype="0" conaffinity="0"/>')
    fx = json.load(open(FX))
    xml = fx["compiled"]["xml"]
    k = xml.rfind("</worldbody>")
    xml = xml[:k] + '<light pos="0.25 -0.1 0.8" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>' + "".join(bodies) + xml[k:]
    k = xml.find("</asset>")
    xml = xml[:k] + "".join(assets) + xml[k:]
    m = mujoco.MjModel.from_xml_string(xml)
    for nm in ("goal_left", "goal_right", "obstacle_box"):
        bid = m.body(nm).id
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] == bid:
                m.geom_rgba[gi][3] = 0.0
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
    m.vis.quality.offsamples = 4
    data = mujoco.MjData(m)
    rnd = mujoco.Renderer(m, H, W, max_geom=20000)
    # Optional supervision ONLY. Allocate segmentation without MSAA, preserve RGB.
    seg_rnd = None
    if os.environ.get('TARGET_MASK_RAW'):
        m.vis.quality.offsamples = 0
        seg_rnd = mujoco.Renderer(m, H, W, max_geom=20000)
        m.vis.quality.offsamples = 4
        seg_rnd.enable_segmentation_rendering()
        seg_fh = open(os.environ['TARGET_MASK_RAW'], 'xb')
        target_geoms_mask = np.flatnonzero(m.geom_bodyid == m.body(f'brick{T}').id)
    b_obs, q_obs, link_obs = d['bodies'], d['q'], d['links']
    jid = [m.joint(n).qposadr[0] for n in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]]
    link_names = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
    mocap = [m.body(f"brick{i}").mocapid[0] for i in range(len(texts))]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = cam_cfg[:3]; cam.distance = cam_cfg[3]; cam.azimuth = cam_cfg[4]; cam.elevation = cam_cfg[5]
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1 if g in (0, 1, 2) else 0
    os.makedirs(raw, exist_ok=True)
    fh = open(os.path.join(raw, "frames.rgb"), "wb")
    worst_link = 0.0

    def box(scene, center, R, lo_, hi_, rgba, width):
        c = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
        Wc = center + c @ R.T
        for a_, b_ in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]:
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, Wc[a_], Wc[b_])
            scene.ngeom += 1
    goal = np.asarray(d["goal"], float)
    Rg = quat_rot(goal[3:])
    frames = range(len(d["t"]))
    if os.environ.get("FRAMES"):
        a_, b_ = map(int, os.environ["FRAMES"].split(":")); frames = range(a_, b_)
    # Optional visibility diagnostic on the actual, updated wrist camera (render-only).
    region_file = os.environ.get('WRIST_REGION_JSON')
    if region_file:
        assert os.environ.get('WRIST') == '1' and os.environ.get('NO_BOX')
        target_geoms = np.flatnonzero(m.geom_bodyid == m.body(f'brick{T}').id)
        regions = []
    follow = os.environ.get("FOLLOW") == "1"; look = None
    for f in frames:
        if follow:   # camera tracks the target part (EMA) so the part in the jaws stays in view
            p = np.asarray(d["bodies"][f][T][:3], float)
            look = p if look is None else 0.85 * look + 0.15 * p
            cam.lookat[:] = look
        data.qpos[jid] = q_obs[f]
        B = b_obs[f]
        for i, mi in enumerate(mocap):
            data.mocap_pos[mi] = B[i][:3]; data.mocap_quat[mi] = B[i][3:]
        mujoco.mj_kinematics(m, data)
        mujoco.mj_camlight(m, data)       # fixed cameras (wrist_cam) follow the arm only after camlight
        for li, ln in enumerate(link_names):
            worst_link = max(worst_link, float(np.linalg.norm(data.xpos[m.body(ln).id] - link_obs[f][li][:3])))
        rnd.update_scene(data, "wrist_cam" if os.environ.get("WRIST") == "1" else cam, opt)
        if not os.environ.get("NO_BOX"):
            box(rnd.scene, B[T][:3], quat_rot(B[T][3:]), lo[T] - 6e-4, hi[T] + 6e-4, [1, 0, 1, 1], 3)
            box(rnd.scene, goal[:3], Rg, lo[T], hi[T], [0, 0.9, 0, 1], 3)
        for rr_ in [float(x) for x in os.environ.get("ARCS", "").split(",") if x]:   # reach arcs on the table
            angs = np.linspace(-math.pi * 0.75, math.pi * 0.75, 120)
            for a0, a1 in zip(angs[:-1], angs[1:]):
                if rnd.scene.ngeom >= rnd.scene.maxgeom:
                    break
                g_ = rnd.scene.geoms[rnd.scene.ngeom]
                mujoco.mjv_initGeom(g_, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([0.9, 0.1, 0.1, 1], np.float32))
                mujoco.mjv_connector(g_, mujoco.mjtGeom.mjGEOM_LINE, 4, np.array([rr_ * math.cos(a0), rr_ * math.sin(a0), 0.0005]),
                                     np.array([rr_ * math.cos(a1), rr_ * math.sin(a1), 0.0005]))
                rnd.scene.ngeom += 1
        if os.environ.get('PUBLIC_CAMERA_JSON'):
            assert f == 0 and not follow
            cams = rnd.scene.camera
            def mean_cam(key): return ((np.asarray(getattr(cams[0],key))+np.asarray(getattr(cams[1],key)))/2).tolist()
            with open(os.environ['PUBLIC_CAMERA_JSON'],'x') as outcam:
                json.dump({key:mean_cam(key) for key in ('pos','forward','up','frustum_near','frustum_top','frustum_bottom')},outcam)
        fh.write(rnd.render().tobytes())
        if seg_rnd is not None:
            seg_rnd.update_scene(data, 'wrist_cam' if os.environ.get('WRIST') == '1' else cam, opt)
            ids = seg_rnd.render()
            mask = (ids[...,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids[...,0], target_geoms_mask)
            seg_fh.write(np.packbits(mask.ravel()).tobytes())
            if os.environ.get('VISIBLE_TABLE_BITS'):
                assert f==0 and len(frames)==1
                tbl=(ids[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids[...,0]==m.geom('table').id)
                with open(os.environ['VISIBLE_TABLE_BITS'],'xb') as tf:tf.write(np.packbits(tbl.ravel()).tobytes())
        if region_file:
            rnd.enable_segmentation_rendering()
            seg = rnd.render(); rnd.disable_segmentation_rendering()
            yy, xx = np.where((seg[...,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[...,0], target_geoms))
            regions.append(dict(t=float(d['t'][f]), pixels=int(xx.size), bbox_xyxy=([int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if xx.size else None)))
    if region_file:
        with open(region_file, 'w') as fout: json.dump(regions, fout)
    fh.close()
    res = json.loads(str(d["result"]))
    json.dump(dict(W=W, H=H, T=len(d["t"]), times_s=d["t"].tolist(), phases=[str(x) for x in d["phase"]], version=str(d["version"]),
                   result=res, max_link_mismatch_mm=worst_link * 1e3), open(os.path.join(raw, "meta.json"), "w"))
    print("rendered", len(d["t"]), "frames", W, "x", H, "max |MuJoCo-kinematics link - engine arm_poses link| mm", round(worst_link * 1e3, 4))


if __name__ == "__main__":
    a = sys.argv
    size = a[a.index("--size") + 1] if "--size" in a else "960x720"
    cam = [float(x) for x in a[a.index("--cam") + 1].split(",")] if "--cam" in a else [0.2, -0.04, 0.03, 0.55, 150, -32]
    main(a[1], a[2], size, cam)
