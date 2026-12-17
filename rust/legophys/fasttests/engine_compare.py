"""Body trace from a fast-test state file in legophys and in the Rapier oracle (same cold state, same velocities).
usage: engine_compare.py STATE.json BODY_INDEX TICKS [EVERY]
Uses fast-test's lp_scene / frozen / oracles helpers exactly as rejudge.py does (cold build + apply_static_boxes;
rapier_run with friction_model coulomb). Prints, per sample: |v|, |w|, KE, tilt of the body z axis, COM z for both engines."""
import json, os, sys
FT = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
import legophys, oracles
from lp_scene import Scene
from frozen import apply_static_boxes, add_static_boxes_to_oracle_scene
st = json.load(open(sys.argv[1])); I = int(sys.argv[2]); T = int(sys.argv[3]); E = int(sys.argv[4]) if len(sys.argv) > 4 else 10
NO_ROLL = os.environ.get("NO_ROLL") == "1"
ZERO_VEL = os.environ.get("ZERO_VEL") == "1"     # start both engines with every body at rest (same poses)
if ZERO_VEL:
    for b in st["bodies"]:
        b["vel"] = [0.0] * 6
def scene(lp=False):
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; man = json.load(open(b["manifest_path"]))
        if lp and NO_ROLL:
            man["material"]["rolling_resistance_m"] = 0.0     # legophys rolling law off (Rapier has none)
        sc.add(man, p[:3], p[3:])
    return sc
def R(q):
    a, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y)],
                     [2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x)],
                     [2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)]])
w = scene(lp=True).build(); why = apply_static_boxes(w, st); assert not why, why
w.set_velocities([b["vel"] for b in st["bodies"]])
mp = w.body_mass_properties()[I]; m = mp["mass_kg"]; Ib = np.asarray(mp["tensor_kg_m2"], float); c_local = np.asarray(mp["center_of_mass_m"], float)
print(f"body {I+1} {mp['name']} m {m*1e3:.3f} g; initial v {np.round(np.asarray(st['bodies'][I]['vel'][:3])*1e3, 3).tolist()} mm/s "
      f"w {np.round(st['bodies'][I]['vel'][3:], 3).tolist()} rad/s")
ov0 = [(a, c, g) for a, c, g in w.current_contacts() if I + 1 in (a, c)]
print("legophys initial contacts on body (a, b, signed gap mm):", [(a, c, round(g * 1e3, 4)) for a, c, g in ov0][:12])
def ke(pose, v, wv):
    Rm = R(pose[3:7]); Iw = Rm @ Ib @ Rm.T
    return 0.5 * m * v @ v + 0.5 * wv @ Iw @ wv
def row(eng, k, pose, vel):
    v, wv = np.asarray(vel[:3]), np.asarray(vel[3:6]); Rm = R(pose[3:7])
    tilt = np.degrees(np.arccos(np.clip(Rm[2, 2], -1, 1))); comz = (np.asarray(pose[:3]) + Rm @ c_local)[2]
    return f"{eng:>8} tick {k:4d} |v| {np.linalg.norm(v)*1e3:7.3f} mm/s |w| {np.linalg.norm(wv):6.3f} rad/s KE {ke(pose, v, wv)*1e9:8.4f} nJ tilt {tilt:7.3f} deg comz {comz*1e3:8.4f} mm"
L = []
for k in range(1, T + 1):
    w.step(1)
    if k % E == 0:
        P = np.asarray(w.poses())[I]; V = np.asarray(w.velocities())[I]; L.append(row("legophys", k, P, V))
sc = scene(); fixed = add_static_boxes_to_oracle_scene(sc, st)
fr = oracles.rapier_run(sc, T, fixed=fixed, record_every=E, velocities=[b["vel"] for b in st["bodies"]] + [None] * len(fixed),
                        extra={"friction_model": "coulomb"})
Rr = []
for j, f in enumerate(fr):
    b = f["bodies"][I]; Rr.append(row("rapier", (j + 1) * E, b[:7], b[7:13]))
for a, b in zip(L, Rr):
    print(a); print(b)
