"""Contact/penetration probe for the target of a recorded run: sink_probe.py RUN.npz
Rebuilds the world with the recorded env (like dense_verify), reports at t0 and after the 0.5 s settle:
current_contacts rows involving the target (negative gap = overlap depth), target bottom z (mesh points) vs the top
face of each touching body (its points within the target's xy footprint)."""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
d = np.load(sys.argv[1], allow_pickle=True)
res = json.loads(str(d["result"]))
os.environ["PILE"] = res["pile"]; os.environ["TARGET"] = str(int(d["target"]))
if res.get("robot_file"):
    os.environ["ROBOT_FILE"] = res["robot_file"]
for k, v in (res.get("env") or {}).items():
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v
import legophys
import pile_pick as _pp
_pp.PILE = Path(res["pile"])
_pp.OFFSET[:] = [float(os.environ.get("OFFX", 0.22)), float(os.environ.get("OFFY", 0)), 0.0]
_pp.YAW[0] = float(np.radians(float(os.environ.get("PILE_YAW_DEG", "0"))))
from pile_pick import shape_points, quat_rot
T = int(d["target"])
w, robot, pile, texts, rim = _pp.build()
locs = [shape_points(t) for t in texts]
names = [r["part_id"] for r in pile["plan"]]


def report(tag):
    P = np.asarray(w.poses())
    rows = [(a, b, g) for a, b, g in w.current_contacts() if T + 1 in (a, b)]
    tw = locs[T] @ quat_rot(P[T][3:]).T + P[T][:3]
    lo, hi = tw[:, :2].min(0), tw[:, :2].max(0)
    out = []
    for a, b, g in rows:
        o = b if a == T + 1 else a
        if o == 0:
            out.append(dict(other="table", gap_mm=round(g * 1e3, 4)))
            continue
        ow = locs[o - 1] @ quat_rot(P[o - 1][3:]).T + P[o - 1][:3]
        m = np.all((ow[:, :2] >= lo) & (ow[:, :2] <= hi), axis=1)
        out.append(dict(other=o - 1, part=names[o - 1], gap_mm=round(g * 1e3, 4),
                        other_top_in_footprint_mm=round(float(ow[m, 2].max()) * 1e3, 3) if m.any() else None))
    print(json.dumps(dict(tag=tag, t=w.time, target=T, part=names[T], target_bottom_mm=round(float(tw[:, 2].min()) * 1e3, 3),
                          target_top_mm=round(float(tw[:, 2].max()) * 1e3, 3), contacts=out)), flush=True)
    bz = float(tw[:, 2].min())
    for j in range(len(P)):
        if j == T:
            continue
        ow = locs[j] @ quat_rot(P[j][3:]).T + P[j][:3]
        m = np.all((ow[:, :2] >= lo - 0.002) & (ow[:, :2] <= hi + 0.002), axis=1)
        if m.any() and bz - 0.012 < ow[m, 2].max() < tw[:, 2].max():
            print(tag, "beneath/adjacent", j, names[j], "top_in_footprint_mm", round(float(ow[m, 2].max()) * 1e3, 3),
                  "z_range_mm", round(float(ow[:, 2].min()) * 1e3, 2), round(float(ow[:, 2].max()) * 1e3, 2), flush=True)
    try:
        led = [r for r in w.current_contacts_with_methods() if T + 1 in (r[0], r[1])]
        print(tag, "methods", [(int(a), int(b), round(g * 1e3, 4), m) for a, b, g, m in led], flush=True)
    except Exception as e:
        print("no methods", e)


report("t0")
q0 = np.asarray(w.joints(), float)
for _ in range(int(round(0.5 / w.dt))):
    _pp.control(w, q0); w.step(1)
report("after_settle")
