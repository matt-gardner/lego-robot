"""s203: per-tick contact rows of #9 (30145p01) in legophys vs Rapier (current FASTTESTS_GEOM_TOL)."""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles
from frozen import load_state, extract
HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 5
st = load_state(f"{HERE}/states/s203_tick14000.json")
sc, ids, _ = extract(st, [21], frozen=[2, 6, 32], dynamic=[9])
b9 = ids[9]
cap = {}
real = subprocess.run
def fake(*a, **kw):
    r = real(*a, **kw); cap["err"] = r.stderr; return r
subprocess.run = fake
oracles.rapier_run(sc, N, record_every=N, extra={"friction_model": "coulomb", "dump_body": b9, "dump_ticks": N})
subprocess.run = real
rap = {}
for line in cap["err"].splitlines():
    if line.startswith("{"):
        t = json.loads(line); rap[t["tick"]] = t["rows"]
w = sc.build()
name = {-1: "table", 0: "env", ids[21]: "#21"}
for k in range(1, N + 1):
    w.step(1)
    if k % EVERY and k != 1:
        continue
    print(f"--- tick {k}")
    for r in sorted(rap.get(k, []), key=lambda r: (r["other"], r["leaf1"], r["leaf2"])):
        if r["dist"] > 1e-4:
            continue
        print(f"  RAP {name.get(r['other'])} leaf {r['leaf1']}/{r['leaf2']} {r['shape1'][:4]}/{r['shape2'][:4]} d {r['dist']*1e3:+.4f} n {np.round(r['normal'],3).tolist()}"
              f" p {np.round(np.array(r['point'])*1e3,2).tolist()} imp {r['impulse']*1e6:.2f} uNs")
    for r in sorted(w.cached_pile_contact_geometry(), key=lambda r: (tuple(r["pair"]), tuple(r["subshapes"]))):
        if b9 + 1 not in r["pair"] or r["signed_gap_m"] > 1e-4:
            continue
        o = [p for p in r["pair"] if p != b9 + 1][0] - 1
        imp = np.array(r.get("solver_impulse_world_ns") or [0, 0, 0]) * 1e6
        print(f"  LP  {name.get(o)} pair {r['pair']} sub {r['subshapes']} gap {r['signed_gap_m']*1e3:+.4f} elig {int(r['solver_eligible'])} n1 {np.round(r['normal_body1'],3).tolist()}"
              f" imp {np.round(imp,2).tolist()} |{np.linalg.norm(imp):.2f}| uNs  keys {sorted(k for k in r if 'point' in k or 'witness' in k)}")
