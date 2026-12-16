"""Exact bore geometry of a stud (cylinder leaf) in a tube (annular_tube leaf) for a cold-built generator pile.
usage: bore_geometry.py ATTEMPT_DIR TUBE_BODY_INDEX TUBE_LEAF STUD_BODY_INDEX STUD_LEAF TICKS(comma)
Indices are python body indices (engine id - 1). For each tick: relative tilt of the axes, axis offset, and the
penetration of the stud surface beyond the bore wall (r - bore > 0 inside the tube wall's material), by azimuth in the
tube frame, over the axial overlap. Reports the deepest point on each side of the bore and the engine's row for the pair."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
import legophys
from lp_scene import Scene
d = sys.argv[1]; TI, TL, SI, SL = map(int, sys.argv[2:6]); TICKS = [int(x) for x in sys.argv[6].split(",")]
pj = json.load(open(os.path.join(d, "pile.json"))); pieces = os.path.join(os.path.dirname(d), "pieces")
names = [p["part_id"] for p in pj["plan"]]
mans = {nm: json.load(open(os.path.join(pieces, nm + ".json"))) for nm in set(names)}
sc = Scene()
for nm, p in zip(names, pj["final_poses_xyzwxyz"]):
    sc.add(mans[nm], list(p[:3]), list(p[3:7]))
w = sc.build()
for sg in pj["static_geometry"]:
    w.add_static_box(list(sg["pos"]), list(sg["half_size"]), list(sg["quat"]), None)
w.set_velocities([list(v) for v in pj["final_velocities"]])
def R(q):
    a, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y)],
                     [2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x)],
                     [2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)]])
tube = mans[names[TI]]["shapes"][TL]; stud = mans[names[SI]]["shapes"][SL]
assert tube["kind"] == "annular_tube" and stud["kind"] == "cylinder", (tube["kind"], stud["kind"])
print(f"tube: body {TI+1} {names[TI]} leaf {TL} r_in {tube['inner_radius_m']*1e3} r_out {tube['outer_radius_m']*1e3} half {tube['half_length_m']*1e3} mm")
print(f"stud: body {SI+1} {names[SI]} leaf {SL} r {stud['radius_m']*1e3} half {stud['half_length_m']*1e3} mm")
def leaf_world(body_pose, leaf):
    Rb = R(body_pose[3:7]); Rl = R(leaf["pose"]["quat"])
    return Rb @ Rl, body_pose[:3] + Rb @ np.asarray(leaf["pose"]["xyz"], float)
tick = 0
for T in TICKS:
    if T > tick:
        w.step(T - tick); tick = T
    P = np.asarray(w.poses())
    Rt, ct = leaf_world(P[TI], tube); Rs, cs = leaf_world(P[SI], stud)
    at, as_ = Rt[:, 2], Rs[:, 2]                     # manifest axes: +Z
    tilt = np.degrees(np.arccos(np.clip(abs(at @ as_), -1, 1)))
    # stud surface samples in the tube frame
    hs, rs = stud["half_length_m"], stud["radius_m"]; ht, bore = tube["half_length_m"], tube["inner_radius_m"]
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False); zz = np.linspace(-hs, hs, 161)
    TH, ZZ = np.meshgrid(th, zz)
    pts_s = np.stack([rs * np.cos(TH), rs * np.sin(TH), ZZ], -1).reshape(-1, 3)
    world = cs + pts_s @ Rs.T
    loc = (world - ct) @ Rt                          # tube frame
    inside = np.abs(loc[:, 2]) <= ht
    r = np.hypot(loc[:, 0], loc[:, 1]); az = np.degrees(np.arctan2(loc[:, 1], loc[:, 0]))
    pen = np.where(inside, r - bore, -np.inf)
    k = int(np.argmax(pen)); az0 = az[k]
    opp = inside & (np.cos(np.radians(az - az0)) < 0)
    k2 = int(np.argmax(np.where(opp, pen, -np.inf)))
    off = (cs - ct) @ Rt
    print(f"\ntick {T}: axis tilt {tilt:.3f} deg, stud centre in tube frame {np.round(off*1e3, 4).tolist()} mm (radial {np.hypot(off[0], off[1])*1e3:.4f})")
    for lab, kk in (("deepest", k), ("opposite side", k2)):
        nrm_local = -np.array([loc[kk, 0], loc[kk, 1], 0]) / max(r[kk], 1e-12)   # bore wall pushes the stud inward
        print(f"  {lab:>13}: penetration {pen[kk]*1e6:7.2f} um at azimuth {az[kk]:7.2f} deg, axial {loc[kk,2]*1e3:+.3f} mm,"
              f" wall normal (world, on stud) {np.round(Rt @ nrm_local, 4).tolist()}")
    # azimuthal profile (max over axial) in 30-deg bins
    prof = []
    for b in range(-180, 180, 30):
        m = inside & (az >= b) & (az < b + 30)
        prof.append(f"{b:+d}:{(pen[m].max() if m.any() else float('nan'))*1e6:+.1f}")
    print("  penetration by azimuth bin (um):", " ".join(prof))
    w.configure_impulse_ledger(True); w.step(1); tick += 1
    rows = [r_ for r_ in w.impulse_ledger(SI + 1)["last_native_interval"].get("pairs", [])
            if {r_["a"].get("body_id"), r_["b"].get("body_id")} == {TI + 1, SI + 1}]
    for r_ in rows:
        print(f"  engine row over tick {tick}: subshapes a{r_['a']['body_id']}/{r_['a']['subshape_id']} b{r_['b']['body_id']}/{r_['b']['subshape_id']}"
              f" n {np.round(r_['normal_world'], 4).tolist()} gap {r_['signed_gap_m']*1e6:.2f} um pt_mm {np.round(np.asarray(r_['application_point_world_m'])*1e3, 3).tolist()} {r_['producer']}")
    w.configure_impulse_ledger(False)
