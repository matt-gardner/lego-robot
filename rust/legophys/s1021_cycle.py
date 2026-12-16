"""s1021 rocking: per-tick rows of body B over one cycle (pairs, leaf, gap, normal, |J|) plus speed."""
import sys
import numpy as np
import legophys
snap, body, t0, t1, every = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
w = legophys.World.restore(open(snap, "rb").read())
w.step(t0)
names = None
for k in range(t0, t1, every):
    w.step(every)
    V = np.array(w.velocities())[body]
    rows = [r for r in w.cached_pile_contact_geometry() if body + 1 in r["pair"] and r["signed_gap_m"] < 5e-5]
    desc = []
    for r in sorted(rows, key=lambda r: (tuple(r["pair"]), tuple(r["subshapes"]))):
        J = np.linalg.norm(r.get("solver_impulse_world_ns") or [0, 0, 0]) * 1e6
        o = [p for p in r["pair"] if p != body + 1][0]
        desc.append(f"{o}:{r['subshapes']}:{r['signed_gap_m']*1e6:+.1f}:{int(r['solver_eligible'])}:{J:.1f}")
    print(f"t{k+every} v_mm_s {np.linalg.norm(V[:3])*1e3:6.2f} w {np.round(V[3:],2).tolist()} rows {len(rows)} {' '.join(desc)}")
