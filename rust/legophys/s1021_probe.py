"""s1021 creep probe: restore the generator snapshot (same build only), step, print body motion and its rows."""
import sys
import numpy as np
import legophys
snap, body, ticks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = legophys.World.restore(open(snap, "rb").read())
P0 = np.array(w.poses())
print("bodies", len(P0), "tick", w.tick)
for k in range(ticks):
    w.step(1)
    if k % max(1, ticks // 8) == 0 or k == ticks - 1:
        P = np.array(w.poses()); V = np.array(w.velocities())
        print(f"t{k+1} d_mm {np.round((P[body,:3]-P0[body,:3])*1e3,3).tolist()} v_mm_s {np.round(V[body,:3]*1e3,2).tolist()} w {np.round(V[body,3:],3).tolist()}")
rows = [r for r in w.cached_pile_contact_geometry() if body + 1 in r["pair"] and r["solver_eligible"]]
print("rows", len(rows))
for r in sorted(rows, key=lambda r: (tuple(r["pair"]), tuple(r["subshapes"]))):
    J = np.array(r.get("solver_impulse_world_ns") or [0, 0, 0]) * 1e6
    print(f"  pair {r['pair']} sub {r['subshapes']} gap {r['signed_gap_m']*1e6:+.2f}um n1 {np.round(r['normal_body1'],3).tolist()} J uNs {np.round(J,3).tolist()}")
