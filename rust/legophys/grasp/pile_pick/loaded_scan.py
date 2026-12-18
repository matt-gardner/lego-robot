"""Loaded/covered targets: parts with >= 1 other part resting on them (another part's points within 1.5 mm above this
part's top surface inside its xy footprint). usage: loaded_scan.py PILE [PILE...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_pick import world_points, quat_rot
import pick_plan

for pile in map(Path, sys.argv[1:]):
    pj = json.loads((pile / "pile.json").read_text())
    texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    P = np.asarray(pj["final_poses_xyzwxyz"], float)
    wd = world_points(P, [np.asarray(pick_plan.dense_points(t))[::3] for t in texts])
    n = len(P); z0 = min(float(w[:, 2].min()) for w in wd)
    cols = {r["part_id"]: None for r in pj["plan"]}
    out = []
    for i in range(n):
        me = wd[i]; lo, hi = me[:, :2].min(0), me[:, :2].max(0)
        on = []
        for j in range(n):
            if j == i:
                continue
            o = wd[j]
            if float(o[:, 2].max()) < float(me[:, 2].min()) or not (np.all(o[:, :2].min(0) <= hi) and np.all(o[:, :2].max(0) >= lo)):
                continue
            m = np.all((o[:, :2] >= lo) & (o[:, :2] <= hi), axis=1)
            if not m.any():
                continue
            # o's points above i's points nearby in xy, within 1.5 mm vertical gap
            oz = o[m]
            d = np.linalg.norm(oz[:, None, :2] - me[None, ::2, :2], axis=2)
            k = d.argmin(1); near = d.min(1) < 0.002
            gap = oz[near, 2] - me[::2][k[near], 2]
            if near.any() and ((gap > -0.0005) & (gap < 0.0015)).sum() >= 3 and float(o[:, 2].mean()) > float(me[:, 2].mean()):
                on.append((j, pj["plan"][j]["part_id"]))
        if on:
            ext = np.ptp(np.asarray(pick_plan.dense_points(texts[i])), axis=0)
            R = quat_rot(P[i][3:]); k_ = int(np.argmax(np.abs(R[2])))
            out.append(dict(i=i, part=pj["plan"][i]["part_id"], ext_mm=np.round(ext * 1e3, 1).tolist(),
                            tilt_deg=round(float(np.degrees(np.arccos(abs(R[2, k_])))), 1),
                            z_mm=[round((float(me[:, 2].min()) - z0) * 1e3, 1), round((float(me[:, 2].max()) - z0) * 1e3, 1)], loaded_by=on))
    out.sort(key=lambda r: -np.prod(r["ext_mm"]))
    print(pile.parent.name, len(out))
    for r in out[:25]:
        print("  ", json.dumps(r))
