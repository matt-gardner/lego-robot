"""Tick-by-tick Rapier contact manifolds for 3245a dropped corner-first from 0.45 m onto 3001 (Coulomb).
Also prints legophys rows (0.6.x on the running wheel) for the same ticks. usage: python rapier_manifold_dump.py [h] [part] [orient]"""
import json, math, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drop_rebound as d
import oracles
from lp_scene import DT

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45
part = sys.argv[2] if len(sys.argv) > 2 else "3245a"
ori = sys.argv[3] if len(sys.argv) > 3 else "corner"
sc, i = d.scene(part, h, ori, "3001")
n = int((math.sqrt(2 * h / 9.81) + 0.06) / DT)
cap = {}
real = subprocess.run
def fake(*a, **k):
    r = real(*a, **k); cap["err"] = r.stderr; return r
subprocess.run = fake
oracles.rapier_run(sc, n, fixed=(), record_every=1, extra={"friction_model": "coulomb", "dump_body": i, "dump_ticks": n})
subprocess.run = real
ticks = [json.loads(l) for l in cap["err"].splitlines() if l.startswith("{")]
touch = [t for t in ticks if any(r["other"] == 0 for r in t["rows"])]
m3001 = json.load(open(os.path.join(d.PIECES, "3001.json")))["shapes"]
mp = json.load(open(os.path.join(d.PIECES, part + ".json")))["shapes"]
print("RAPIER first touching ticks (other=0 is 3001):")
for t in touch[:8]:
    for r in t["rows"]:
        if r["other"] != 0:
            continue
        # leaf1/leaf2 index colliders per body; the part is collider1 unless flip
        lp, lo = (r["leaf2"], r["leaf1"]) if r["flip"] else (r["leaf1"], r["leaf2"])
        sp, so = (r["shape2"], r["shape1"]) if r["flip"] else (r["shape1"], r["shape2"])
        print(f" tick {t['tick']:4d} pt{r['i']}/{r['n_points']} dist {r['dist']*1e3:+.4f} mm  {part} leaf {lp} {sp}  vs 3001 leaf {lo} {so}"
              f"  fid {r['fid1']}/{r['fid2']}  n {np.round(r['normal'], 3).tolist()}  p {np.round(np.array(r['point']) * 1e3, 3).tolist()} mm  imp {r['impulse']:.2e}")
# legophys rows on the same build
w = sc.build()
print("LEGOPHYS rows (pair with 3001):")
shown = 0
for k in range(n):
    w.step(1)
    rows = [r for r in w.cached_pile_contact_geometry() if sorted(r["pair"]) == [1, 2] and r["signed_gap_m"] < 2e-4]
    if rows:
        for r in rows:
            print(f" tick {k + 1:4d} sub {r['subshapes']} gap {r['signed_gap_m']*1e3:+.4f} mm eligible {r['solver_eligible']}"
                  f"  n1 {np.round(r['normal_body1'], 3).tolist()}  imp {np.round(r.get('solver_impulse_world_ns') or [0, 0, 0], 8).tolist()}")
        shown += 1
        if shown >= 6:
            break
print("3001 leaf kinds:", [s["kind"] for s in m3001][:12], "...", len(m3001))
print(part, "leaf kinds:", [s["kind"] for s in mp])
