"""Where the jaws hold the part (contact z range per jaw link) vs the part's COM height, per phase (jaw probe npy).
usage: jaw_where.py RUN.npz"""
import json, sys
import numpy as np
from pile_pick import quat_rot
d = np.load(sys.argv[1], allow_pickle=True); j = np.load(sys.argv[1] + ".jaw.npy", allow_pickle=True)
T = int(d["target"]); man = json.loads(json.loads(str(d["texts"]))[T]); com_b = np.asarray(man["inertial"]["center_of_mass_m"])
t = np.asarray(d["t"]); B = d["bodies"]
out = {}
for ph in ("close", "lift", "transport", "place"):
    E = [e for e in j if e["phase"] == ph]
    if not E:
        continue
    row = {}
    for li in (4, 5):
        L = [e["links"][li] for e in E if li in e["links"]]
        if not L:
            row[li] = None; continue
        L = np.asarray(L, float)
        row[li] = dict(frac=round(len(L) / len(E), 2), F_med=round(float(np.median(L[:, 0])), 2), zmin_mm=round(float(np.median(L[:, 1])) * 1e3, 2),
                       zmax_mm=round(float(np.median(L[:, 2])) * 1e3, 2), rows_med=float(np.median(L[:, 3])))
    e0 = E[len(E) // 2]; f = int(np.argmin(np.abs(t - e0["t"])))
    com_w = B[f][T][:3] + quat_rot(B[f][T][3:]) @ com_b
    out[ph] = dict(jaw=row, part_zlo_mm=round(e0["zlo"] * 1e3, 2), part_zhi_mm=round(e0["zhi"] * 1e3, 2), com_z_mm=round(float(com_w[2]) * 1e3, 2))
print(json.dumps(dict(run=sys.argv[1].split("/")[-1], part=man["part_id"], mass_g=round(man["inertial"]["mass_kg"] * 1e3, 2), **out)))
