"""Single-part drop rebound vs Lego-scale Rapier (Coulomb).
Each case: one part dropped from rest at a height and orientation (flat / edge / corner) onto the table
(base=table) or onto a resting 3001 2x4 brick 4 mm off-centre (base=3001). After first contact: peak horizontal
speed and peak upward speed of the part in the next 0.15 s, and the translational-energy ratio
trans_ratio = peak post-impact translational KE / KE just before impact (energy_ratio also counts rotation).
usage: python drop_rebound.py [rapier|rapier_simplified] [--base 3001] [parts...]"""
import json, math, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene, DT, TABLE_Z, quat_axis, quat_mul

PIECES = "/mnt/dockyard/lego-robot-data/outputs/pile-check80-eb43428-v26/seed_00609/pieces"
PARTS = ("3008", "3245a", "79306-f1")
HEIGHTS = (0.2, 0.45)
ORIENT = {"flat": quat_axis([1, 0, 0], 0.0),
          "edge": quat_axis([1, 0, 0], math.radians(45)),
          "corner": quat_mul(quat_axis([0, 1, 0], math.radians(35.264)), quat_axis([1, 0, 0], math.radians(45)))}


def scene(part, h, ori, base=None):
    m = json.load(open(os.path.join(PIECES, part + ".json")))
    sc = Scene()
    if base:
        import legophys
        b = json.load(open(os.path.join(PIECES, base + ".json")))
        zmin = legophys.World.from_catalog_part(json.dumps(b), xyz=[0, 0, 0.1], wxyz=[1, 0, 0, 0]).body_mass_properties()[0]["collision_bounds_m"][0][2]
        sc.add(b, [0.0, 0.0, TABLE_Z - zmin + 1e-5], [1, 0, 0, 0])
    sc.add(m, [0.004 if base else 0.0, 0.0, TABLE_Z + h], ORIENT[ori])
    return sc, len(sc.items) - 1


def qmat(q):
    a, b, c, d = q
    return np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])


def metrics(V, mass, I, R):
    vz = V[:, 2]
    k0 = next((k for k in range(1, len(vz)) if vz[k] > vz[k - 1] + 0.5 * 9.81 * DT + 1e-3), None)
    if k0 is None:
        return None
    pre = 0.5 * mass * float(np.dot(V[k0 - 1, :3], V[k0 - 1, :3]))
    # impulse complete: first tick after k0 where the part is in free flight (dv == g dt within 2%) for 2 ticks;
    # if it never leaves contact within 50 ms, use k0 + 25 ticks
    g = np.array([0, 0, -9.81 * DT])
    free = [k for k in range(k0 + 1, min(len(V) - 1, k0 + 25))
            if np.linalg.norm(V[k, :3] - V[k - 1, :3] - g) < 0.02 * 9.81 * DT and np.linalg.norm(V[k + 1, :3] - V[k, :3] - g) < 0.02 * 9.81 * DT]
    k1 = free[0] if free else min(len(V) - 1, k0 + 25)
    win = range(k1, min(len(vz), k0 + int(0.15 / DT)))
    if len(win) == 0:
        win = range(k1, k1 + 1)
    hs = max(float(np.linalg.norm(V[k, :2])) for k in win); up = max(max(float(vz[k]), 0.0) for k in win)
    ke = [0.5 * mass * float(V[k1, :3] @ V[k1, :3]) + 0.5 * float(V[k1, 3:] @ (R[k1] @ I @ R[k1].T) @ V[k1, 3:])]
    kt = [0.5 * mass * float(V[k1, :3] @ V[k1, :3])]
    hs1 = float(np.linalg.norm(V[k1, :2]))
    return {"t_impact": round(k0 * DT, 4), "impulse_ticks": int(k1 - k0), "left_contact": bool(free), "v_impact": round(float(-vz[k0 - 1]), 3),
            "release_hspeed": round(hs1, 4), "peak_hspeed": round(hs, 4), "peak_up": round(up, 4), "energy_ratio": round(max(ke) / pre, 4), "trans_ratio": round(max(kt) / pre, 4)}


def run_legophys(part, h, ori, base=None):
    sc, i = scene(part, h, ori, base); w = sc.build()
    mp = w.body_mass_properties()[i]
    n = int((math.sqrt(2 * h / 9.81) + 0.3) / DT)
    V, R = [], []
    for _ in range(n):
        w.step(1); P = np.asarray(w.poses())[i]
        V.append(np.asarray(w.velocities())[i]); R.append(qmat(P[3:]))
    return metrics(np.array(V), mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array(R))


def run_rapier(part, h, ori, base=None, coulomb=True):
    import oracles
    sc, i = scene(part, h, ori, base)
    n = int((math.sqrt(2 * h / 9.81) + 0.3) / DT)
    fr = oracles.rapier_run(sc, n, fixed=(), record_every=1, extra={"friction_model": "coulomb"} if coulomb else {})
    X = np.array([f["bodies"][i] for f in fr])           # xyz wxyz linvel angvel
    mp = sc.build().body_mass_properties()[i]
    return metrics(X[:, 7:13], mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array([qmat(x[3:7]) for x in X]))


def cases(parts=PARTS):
    return [(p, h, o) for p in parts for h in HEIGHTS for o in ORIENT]


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0].startswith("rapier") else "legophys"
    base = None
    if "--base" in args:
        k = args.index("--base"); base = args[k + 1]; del args[k:k + 2]
    parts = args or PARTS
    tag = mode
    if mode == "legophys":
        import legophys
        tag = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8] + os.environ.get("TAG", "")
    for p, h, o in cases(parts):
        r = run_legophys(p, h, o, base) if mode == "legophys" else run_rapier(p, h, o, base, coulomb=(mode == "rapier"))
        print(json.dumps({"engine": tag, "base": base or "table", "part": p, "h": h, "orient": o, **(r or {"error": "no impact"})}), flush=True)
