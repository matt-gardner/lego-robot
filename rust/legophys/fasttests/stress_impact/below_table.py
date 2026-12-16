"""For failed attempts with no_part_below_table: find parts that end far below the table and report where/when
they crossed the table top plane (inside the table footprint => tunnelling candidate; outside => fell off edge).
usage: below_table.py ATTEMPT_DIR..."""
import json, sys
import numpy as np

for d in sys.argv[1:]:
    z = np.load(d + "/generation-poses.npz"); F = z["poses_xyzwxyz"].astype(float); T = z["time_s"]
    pile = json.load(open(d + "/pile.json"))
    for i in np.where(np.nan_to_num(F[-1, :, 2], nan=0) < -0.05)[0]:
        zz = F[:, i, 2]; ok = ~np.isnan(zz)
        k = int(np.where(ok & (zz < -0.02))[0][0])
        kp = k - 1
        while kp > 0 and np.isnan(zz[kp]): kp -= 1
        print(json.dumps({"attempt": d.split("lego-canonical/")[-1], "part": str(z["part_ids"][i]), "index": int(i),
                          "spawn_s": pile["plan"][i]["spawn_time_s"], "spawn_xyz": pile["plan"][i]["spawn_xyz_m"],
                          "t_before": float(T[kp]), "xyz_before": F[kp, i, :3].round(4).tolist(),
                          "t_after": float(T[k]), "xyz_after": F[k, i, :3].round(4).tolist(),
                          "hspeed_before": float(np.linalg.norm(F[kp, i, :2] - F[kp - 1, i, :2]) / (T[kp] - T[kp - 1])),
                          "vz_before": float((F[kp, i, 2] - F[kp - 1, i, 2]) / (T[kp] - T[kp - 1]))}))
