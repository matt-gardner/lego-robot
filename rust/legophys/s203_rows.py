"""s203_wedge_partner_dynamic: pair-by-pair Rapier manifolds (default and hi-res faceting) vs legophys rows.
usage: python s203_rows.py [ticks_dump] ; set FASTTESTS_GEOM_TOL for hi-res Rapier."""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles
from frozen import load_state, extract
HERE = os.path.dirname(os.path.abspath(__file__))
nd = int(sys.argv[1]) if len(sys.argv) > 1 else 3
st = load_state(f"{HERE}/states/s203_tick14000.json")
sc, ids, fr = extract(st, [21], frozen=[2, 6, 32], dynamic=[9])
inv = {v: k for k, v in ids.items()}
print("ids", ids, "n items", len(sc.items))
for k, (m, x, q) in enumerate(sc.items):
    mm = json.loads(m)
    print(k, inv.get(k, "env"), [s["kind"] for s in mm["shapes"]][:20], len(mm["shapes"]))
for body in (ids[21], ids[9]):
    cap = {}
    real = subprocess.run
    def fake(*a, **kw):
        r = real(*a, **kw); cap["err"] = r.stderr; return r
    subprocess.run = fake
    frm = oracles.rapier_run(sc, 1000, record_every=250, extra={"friction_model": "coulomb", "dump_body": body, "dump_ticks": nd})
    subprocess.run = real
    R = np.array([[b[:3] for b in f["bodies"]] for f in frm])
    print(f"RAPIER tol={os.environ.get('FASTTESTS_GEOM_TOL','default')} body {body}: drift mm",
          np.round(np.linalg.norm(R[:, body] - R[0, body], axis=1) * 1e3, 4).tolist())
    for line in cap["err"].splitlines():
        if not line.startswith("{"):
            continue
        t = json.loads(line)
        if t["tick"] != nd:
            continue
        rows = sorted(t["rows"], key=lambda r: (r["other"], r["leaf1"], r["leaf2"]))
        for r in rows:
            print(f"  t{t['tick']} other {r['other']} leaf {r['leaf1']}/{r['leaf2']} {r['shape1']}/{r['shape2']} flip {r['flip']} pt{r['i']}/{r['n_points']}"
                  f" d {r['dist']*1e3:+.4f} n {np.round(r['normal'],3).tolist()} p {np.round(np.array(r['point'])*1e3,2).tolist()} imp {r['impulse']:.2e}")
w = sc.build()
for k in range(nd):
    w.step(1)
print("LEGOPHYS rows at tick", nd)
for r in sorted(w.cached_pile_contact_geometry(), key=lambda r: tuple(sorted(r["pair"]))):
    if not (set(r["pair"]) & {ids[21] + 1, ids[9] + 1}) or r["signed_gap_m"] > 2e-4:
        continue
    imp = r.get("solver_impulse_world_ns") or [0, 0, 0]
    print(f"  pair {r['pair']} sub {r['subshapes']} gap {r['signed_gap_m']*1e3:+.4f} elig {r['solver_eligible']} n1 {np.round(r['normal_body1'],3).tolist()}"
          f" p {np.round(np.array(r.get('point_world', r.get('witness_world', [0,0,0])))*1e3,2).tolist()} imp {np.round(np.array(imp)*1e6,3).tolist()} uNs")
print("legophys pair ids: table 0, env 1, #21", ids[21] + 1, "#9", ids[9] + 1)
P0 = np.array(w.poses())
for k in range(1000 - nd):
    w.step(1)
    if (k + nd + 1) % 100 == 0:
        P = np.array(w.poses())
        print(f" t{k+nd+1} drift mm #21 {np.linalg.norm(P[ids[21]][:3]-P0[ids[21]][:3])*1e3:.4f} #9 {np.linalg.norm(P[ids[9]][:3]-P0[ids[9]][:3])*1e3:.4f}")
