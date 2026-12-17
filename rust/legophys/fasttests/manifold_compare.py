"""Per-tick contact rows of one body against chosen partners in legophys (impulse ledger) and the Rapier oracle
(dump_body), from a fast-test state file. usage: manifold_compare.py STATE.json BODY_INDEX PARTNER_INDICES(comma) TICKS
Indices are python body indices (engine id - 1). Prints point count, normal, depth, |Jt|/Jn per row, and mu used."""
import json, os, subprocess, sys
FT = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests"
sys.path.insert(0, FT)
import numpy as np
import legophys, oracles
from lp_scene import Scene
from frozen import apply_static_boxes, add_static_boxes_to_oracle_scene
st = json.load(open(sys.argv[1])); I = int(sys.argv[2]); PART = [int(x) for x in sys.argv[3].split(",")]; T = int(sys.argv[4])
def scene():
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    return sc
names = [b["name"] for b in st["bodies"]]
mu = {i: json.load(open(st["bodies"][i]["manifest_path"]))["material"]["friction"] for i in [I] + PART}
print("material mu:", {names[i]: mu[i] for i in mu}, "-> pair mu (max rule, both engines):", {names[p]: max(mu[I], mu[p]) for p in PART})
# ---- legophys
w = scene().build(); assert not apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
w.configure_impulse_ledger(True)
L = {}
for k in range(1, T + 1):
    w.step(1)
    last = w.impulse_ledger(I + 1)["last_native_interval"]
    for r in last.get("pairs", []):
        ids = (r["a"].get("body_id"), r["b"].get("body_id"))
        other = ids[0] if ids[1] == I + 1 else ids[1]
        if other is None or other - 1 not in PART or r["phase"] != "solver_final":
            continue
        mine = r["b"] if r["b"]["body_id"] == I + 1 else r["a"]; theirs = r["a"] if mine is r["b"] else r["b"]
        sg = 1.0 if mine is r["b"] else -1.0
        Jn = float(np.linalg.norm(r["normal_impulse_on_b_world_ns"])); Jt = float(np.linalg.norm(r["tangent_impulse_on_b_world_ns"]))
        L.setdefault(k, []).append((names[other - 1], f"{mine['subshape_id']}/{theirs['subshape_id']}", r["producer"],
                                    np.round(sg * np.asarray(r["normal_world"]), 4).tolist(), r["signed_gap_m"] * 1e6, Jn, Jt / Jn if Jn > 0 else float("nan"),
                                    np.round(np.asarray(r["application_point_world_m"]) * 1e3, 3).tolist()))
# ---- Rapier
sc = scene(); fixed = add_static_boxes_to_oracle_scene(sc, st)
cap = {}; real = subprocess.run
def fake(*a, **k):
    r_ = real(*a, **k); cap["err"] = r_.stderr; return r_
subprocess.run = fake
oracles.rapier_run(sc, T, fixed=fixed, record_every=T, velocities=[b["vel"] for b in st["bodies"]] + [None] * len(fixed),
                   extra={"friction_model": "coulomb", "dump_body": I, "dump_ticks": T})
subprocess.run = real
RT = {}
for line in cap["err"].splitlines():
    if not line.startswith("{"):
        continue
    t = json.loads(line)
    for r in t["rows"]:
        if r["other"] not in PART:
            continue
        lp, lo = (r["leaf2"], r["leaf1"]) if r["flip"] else (r["leaf1"], r["leaf2"])
        sp, so = (r["shape2"], r["shape1"]) if r["flip"] else (r["shape1"], r["shape2"])
        n = np.asarray(r["normal"]) * (1 if r["flip"] else -1)      # rapier normal is from collider1 to collider2; report into BODY
        jt = float(np.hypot(*r["tangent_impulse"]))
        RT.setdefault(t["tick"], []).append((names[r["other"]], f"{lp}/{lo} {sp}/{so}", f"pt{r['i']}/{r['n_points']} solver {r['n_solver']}",
                                             np.round(n, 4).tolist(), r["dist"] * 1e6, r["impulse"], jt / r["impulse"] if r["impulse"] > 0 else float("nan"),
                                             np.round(np.asarray(r["point"]) * 1e3, 3).tolist()))
for k in range(1, T + 1):
    print(f"--- tick {k}")
    for r in L.get(k, []):
        print(f"  legophys {r[0]:>10} leaf {r[1]:>6} {r[2]:<28} n {r[3]} gap {r[4]:+8.3f} um Jn {r[5]:.3e} t/n {r[6]:.3f} pt_mm {r[7]}")
    for r in RT.get(k, RT.get(k - 1, [])) if k in RT or (k - 1) in RT else []:
        print(f"  rapier   {r[0]:>10} leaf {r[1]:<26} {r[2]:<16} n {r[3]} dist {r[4]:+8.3f} um Jn {r[5]:.3e} t/n {r[6]:.3f} pt_mm {r[7]}")
print("rapier dumped ticks:", sorted(RT)[:5], "...", sorted(RT)[-3:] if RT else None)
