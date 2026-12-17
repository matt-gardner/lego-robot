"""Per-witness complementarity on one leaf pair from a fast-test state file (legophys, impulse ledger).
usage: pair_complementarity.py STATE.json BODY_INDEX OTHER_INDEX MYLEAF/THEIRLEAF TICKS
For each ledger row of the leaf pair: gap, relative normal velocity at the application point before and after the step
(BODY minus OTHER material velocity along the normal into BODY; + = separating), Jn, Jt, t/n and the e=0 complementarity
conditions: Jn>0 => vn_after ~ 0 (here |vn| <= TOL), Jn=0 => vn_after >= -TOL. Bias: rows with gap > 5 um are speculative."""
import json, os, sys
FT = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
import legophys
from lp_scene import Scene
from frozen import apply_static_boxes
st = json.load(open(sys.argv[1])); I, O = int(sys.argv[2]), int(sys.argv[3]); LEAF = sys.argv[4]; T = int(sys.argv[5])
TOL = 1e-6   # m/s
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build(); assert not apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
mp = {r["id"]: r for r in w.body_mass_properties()}
def R(q):
    a, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y)],
                     [2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x)],
                     [2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)]])
def snap():
    P, V = np.asarray(w.poses()), np.asarray(w.velocities())
    out = {}
    for i in (I + 1, O + 1):
        c = P[i - 1][:3] + R(P[i - 1][3:7]) @ np.asarray(mp[i]["center_of_mass_m"], float)
        out[i] = (c, V[i - 1][:3].copy(), V[i - 1][3:].copy())
    return out
def vpt(s, i, p):
    c, v, o = s[i]; return v + np.cross(o, p - c)
w.configure_impulse_ledger(True)
print(f"body {I+1} {st['bodies'][I]['name']} vs {O+1} {st['bodies'][O]['name']} leaves {LEAF}; LEGOPHYS_SUBSTEPS={os.environ.get('LEGOPHYS_SUBSTEPS', 'default(4)')}")
print(f"{'tick':>4} {'gap_um':>8} {'class':>11} {'vn_bef':>9} {'vn_aft':>9} {'Jn_Ns':>10} {'Jt_Ns':>10} {'t/n':>6}  complementarity   pt_mm")
for k in range(1, T + 1):
    s0 = snap(); w.step(1); s1 = snap()
    last = w.impulse_ledger(I + 1)["last_native_interval"]
    for r in last.get("pairs", []):
        if r["phase"] != "solver_final" or {r["a"].get("body_id"), r["b"].get("body_id")} != {I + 1, O + 1}:
            continue
        mine = r["b"] if r["b"]["body_id"] == I + 1 else r["a"]; theirs = r["a"] if mine is r["b"] else r["b"]
        if f"{mine['subshape_id']}/{theirs['subshape_id']}" != LEAF:
            continue
        sg = 1.0 if mine is r["b"] else -1.0
        n = sg * np.asarray(r["normal_world"], float); p = np.asarray(r["application_point_world_m"], float)
        vb = float((vpt(s0, I + 1, p) - vpt(s0, O + 1, p)) @ n); va = float((vpt(s1, I + 1, p) - vpt(s1, O + 1, p)) @ n)
        Jn = float(np.linalg.norm(r["normal_impulse_on_b_world_ns"])); Jt = float(np.linalg.norm(r["tangent_impulse_on_b_world_ns"]))
        gap = r["signed_gap_m"] * 1e6
        cls = "penetrated" if gap < 0 else ("touching" if gap <= 5 else "speculative")
        if Jn > 0:
            ok = "OK (Jn>0, vn~0)" if abs(va) <= TOL else f"VIOLATED (Jn>0, vn {va*1e3:+.4f} mm/s)"
        else:
            ok = "OK (Jn=0, vn>=0)" if va >= -TOL else f"VIOLATED (Jn=0, vn {va*1e3:+.4f} mm/s approaching)"
        print(f"{k:>4} {gap:>+8.3f} {cls:>11} {vb*1e3:>+9.4f} {va*1e3:>+9.4f} {Jn:>10.3e} {Jt:>10.3e} {Jt/Jn if Jn else float('nan'):>6.3f}  {ok:<36} {np.round(p*1e3, 3).tolist()}")
print("(vn in mm/s)")
