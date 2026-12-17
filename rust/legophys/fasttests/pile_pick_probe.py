"""Probe pile_pick_top_ramped replays: per-segment arm contacts, jaw loads, target pose in the link-4 frame.
usage: pile_pick_probe.py FASTTESTS_DIR OUT.json   (PYTHONPATH=<wheel>)"""
import json, os, sys
import numpy as np
ft, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, ft)
import legophys
from lp_scene import quat_rot

fx = json.load(open(os.path.join(ft, "fixtures", "pile_pick_top_ramped.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
names = ["base"] + [p["manifest"]["part_id"] for p in fx["parts"]]
tgt = 7
sch = fx["schedule"]
i_close = next(i for i, (g, _t) in enumerate(sch) if g[5] < -0.17)


def rel(a, b):
    Ra = np.asarray(quat_rot(a[3:7])); Rb = np.asarray(quat_rot(b[3:7]))
    p = Ra.T @ (np.asarray(b[:3]) - np.asarray(a[:3]))
    R = Ra.T @ Rb
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return p, R, ang


log, anchor, Ranchor = [], None, None
for i, (g, ticks) in enumerate(sch):
    w.control(list(map(float, g)))
    sub = max(1, ticks // 10) if i >= i_close - 1 else ticks
    done = 0
    while done < ticks:
        n = min(sub, ticks - done); w.step(n); done += n
        if i >= i_close - 1:
            a4 = w.arm_poses()[4]; P = w.poses()[tgt]
            p, R, _ = rel(a4, P)
            if i > i_close and anchor is None:
                anchor, Ranchor = p, R
            slip = None if anchor is None else float(np.linalg.norm(p - anchor) * 1e3)
            rot = None if Ranchor is None else float(np.degrees(np.arccos(np.clip((np.trace(Ranchor.T @ R) - 1) / 2, -1, 1))))
            ac = [(int(l), int(b), names[b] if 0 <= b < len(names) else "?", round(float(d) * 1e6, 1)) for l, b, d in w.arm_contacts()] \
                if hasattr(w, "arm_contacts") else None
            log.append({"seg": i, "tick_in_seg": done, "t": round(float(w.time), 4), "q5": float(w.joints()[5]), "goal5": float(g[5]),
                        "tgt_z_mm": float(P[2] * 1e3), "slip_mm": slip, "rot_deg": rot,
                        "jaw_loads_tgt": [float(x) for x in w.jaw_loads(tgt + 1)], "arm_contacts": ac})
json.dump({"i_close": i_close, "n_seg": len(sch), "target_part": names[tgt + 1] if tgt + 1 < len(names) else None, "log": log}, open(out, "w"), indent=1)
prev = None
for e in log:
    key = (e["seg"], tuple(sorted(set((c[0], c[1]) for c in (e["arm_contacts"] or [])))))
    if key != prev or (e["slip_mm"] or 0) > 0.05:
        print(e["seg"], e["t"], "q5 %.4f" % e["q5"], "z %.2f" % e["tgt_z_mm"], "slip", None if e["slip_mm"] is None else round(e["slip_mm"], 3),
              "rot", None if e["rot_deg"] is None else round(e["rot_deg"], 2), "loads", [round(x, 2) for x in e["jaw_loads_tgt"]], "contacts", e["arm_contacts"])
    prev = key
