"""RL-rest check for one accepted pile: 30 s with no input.
Modes: warm = restore pile_dir/world.snapshot (needs the snapshot's build); cold = rebuild from pile.json
final_poses_xyzwxyz in plan order exactly as the generator does (first part via World.from_catalog_part, v13
rim static boxes from pile.json scene, then add_catalog_part), ZERO velocities.
Per body, measured per tick: net displacement from t=0 and path length at 1/5/30 s, max linear speed.
Lost/out: any body with z < -0.05 m or |x|,|y| > on_table_region_limit at the end.
usage: rl_rest.py PILE_DIR warm|cold OUT.jsonl [T=30]"""
import hashlib, json, os, sys, time
import numpy as np
import legophys
pdir, mode, out = sys.argv[1:4]; T = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
sdir = os.path.dirname(pdir.rstrip("/"))
pj = json.load(open(os.path.join(pdir, "pile.json")))
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
row = {"pile": pdir.split("lego-canonical/")[-1], "mode": mode, "native": nat[:8], "T": T}
if mode == "warm":
    w = legophys.World.restore(open(os.path.join(pdir, "world.snapshot"), "rb").read())
else:
    man = json.load(open(os.path.join(sdir, "manifest.json")))["parts"]
    text = lambda pid: open(man[pid]["manifest"] if os.path.exists(man[pid]["manifest"]) else os.path.join(sdir, "pieces", pid + ".json")).read()
    w = None
    for r, p in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
        if w is None:
            w = legophys.World.from_catalog_part(text(r["part_id"]), xyz=list(p[:3]), wxyz=list(p[3:]))
            rim = (pj.get("scene") or {}).get("rim")
            if rim:
                for c, h in rim["boxes"]:
                    w.add_static_box(list(map(float, c)), list(map(float, h)), [1., 0., 0., 0.])
        else:
            w.add_catalog_part(text(r["part_id"]), list(p[:3]), list(p[3:]))
    w.set_velocities([[0.0] * 6 for _ in pj["plan"]])
dt = w.dt
P0 = np.asarray(w.poses())[:, :3].copy(); prev = P0.copy()
n = len(P0); path = np.zeros(n); vmax = np.zeros(n)
Q = np.asarray(w.poses())[:, 3:7].copy()
spw = round(1 / dt); nw = round(T / dt) // spw
W_tp, W_rp, W_v, W_w = (np.zeros((nw, n)) for _ in range(4))  # per 1 s window: trans path m, rot path rad, peak |v|, peak |w|
W_tp30, W_rp30 = np.zeros((nw, n)), np.zeros((nw, n))  # same paths sampled at the 30 fps observation rate
fps_ticks = [round(j / 30 / dt) for j in range(1, int(T * 30) + 1)]; fps_set = set(fps_ticks)
F_prev, FQ_prev = P0.copy(), Q.copy()
marks = {round(1 / dt): "1s", round(5 / dt): "5s", round(T / dt): f"{int(T)}s"}
t0 = time.time()
for k in range(1, round(T / dt) + 1):
    w.step(1)
    PP = np.asarray(w.poses()); P = PP[:, :3]; Qn = PP[:, 3:7]
    seg = np.linalg.norm(P - prev, axis=1)
    path += seg; prev = P
    ang = 2 * np.arccos(np.clip(np.abs((Q * Qn).sum(1)), 0, 1)); Q = Qn
    V = np.asarray(w.velocities()); lv = np.linalg.norm(V[:, :3], axis=1); av = np.linalg.norm(V[:, 3:6], axis=1)
    vmax = np.maximum(vmax, lv)
    wi = min((k - 1) // spw, nw - 1)
    W_tp[wi] += seg; W_rp[wi] += ang; W_v[wi] = np.maximum(W_v[wi], lv); W_w[wi] = np.maximum(W_w[wi], av)
    if k in fps_set:
        W_tp30[wi] += np.linalg.norm(P - F_prev, axis=1)
        W_rp30[wi] += 2 * np.arccos(np.clip(np.abs((FQ_prev * Qn).sum(1)), 0, 1))
        F_prev, FQ_prev = P.copy(), Qn.copy()
    if k in marks:
        net = np.linalg.norm(P - P0, axis=1) * 1e3
        i = int(np.argmax(net)); j = int(np.argmax(path))
        row[marks[k]] = {"max_net_mm": float(net[i]), "net_body": i, "net_part": pj["plan"][i]["part_id"],
                         "max_path_mm": float(path[j] * 1e3), "path_body": j, "n_net_gt_0p1mm": int((net > 0.1).sum()),
                         "n_net_gt_1mm": int((net > 1).sum())}
        if marks[k] == "5s" and os.environ.get("SCREEN") and path.max() * 1e3 < 0.01:
            row["stopped_at_rest_after_5s"] = True  # screen: < 0.01 mm path for every body over 5 s
            break
lim = pj.get("on_table_region_limit_m", 0.395)
lost = [int(i) for i in np.where((prev[:, 2] < -0.05) | (np.abs(prev[:, 0]) > lim) | (np.abs(prev[:, 1]) > lim))[0]]
row.update(max_speed_m_s=float(vmax.max()), max_speed_body=int(np.argmax(vmax)), lost_or_out=lost,
           bodies=n, wall_s=time.time() - t0)
L5 = slice(max(0, nw - 5), nw)
row["last5s"] = {"max_lin_speed_mm_s": float(W_v[L5].max() * 1e3), "max_ang_speed_rad_s": float(W_w[L5].max()),
                 "lin_body": int(W_v[L5].max(0).argmax()), "ang_body": int(W_w[L5].max(0).argmax()),
                 "n_bodies_gt_1mm_s": int((W_v[L5].max(0) > 1e-3).sum()), "n_bodies_gt_0p1rad_s": int((W_w[L5].max(0) > 0.1).sum()),
                 "max_trans_path_mm": float(W_tp[L5].sum(0).max() * 1e3), "max_rot_path_rad": float(W_rp[L5].sum(0).max()),
                 "fps30_max_trans_path_per_s_mm": float(W_tp30[L5].max() * 1e3), "fps30_max_rot_path_per_s_rad": float(W_rp30[L5].max()),
                 "fps30_n_bodies_trans_gt_1mm_per_s": int((W_tp30[L5].max(0) > 1e-3).sum()),
                 "fps30_n_bodies_rot_gt_0p1rad_per_s": int((W_rp30[L5].max(0) > 0.1).sum())}
os.makedirs(os.path.join(os.path.dirname(out) or ".", "windows"), exist_ok=True)
np.savez_compressed(os.path.join(os.path.dirname(out) or ".", "windows",
                                 row["pile"].replace("/", "__") + f"__{mode}__{nat[:8]}.npz"),
                    trans_path_m=W_tp.astype(np.float32), rot_path_rad=W_rp.astype(np.float32),
                    trans_path_30fps_m=W_tp30.astype(np.float32), rot_path_30fps_rad=W_rp30.astype(np.float32),
                    peak_lin_m_s=W_v.astype(np.float32), peak_ang_rad_s=W_w.astype(np.float32),
                    part_ids=np.array([r["part_id"] for r in pj["plan"]]))
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
