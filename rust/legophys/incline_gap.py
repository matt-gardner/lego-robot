"""Incline gap-sweep probe: per-tick velocity of the cube for each start gap."""
import math, sys, os
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, "/workspace/wt-ft-suite2/rust/legophys/fasttests")
import numpy as np
import legophys
from scenes import incline_scene

th = math.radians(35)
n = np.array([-math.sin(th), 0, math.cos(th)])
sc, d = incline_scene(th, s=0.2, length=0.24)
(me, xe, qe), (mb, xb, qb) = sc.items
gaps = [float(g) for g in sys.argv[2].split(",")] if len(sys.argv) > 2 else \
    [0.0, 1e-9, 4.9e-9, 5.4e-9, 5.9e-9, 6.4e-9, 6.85e-9, 1e-6, 1e-5, -1e-6]
for g in gaps:
    w = legophys.World.from_catalog_part(me, xyz=[0, 0, 0], wxyz=qe)
    w.add_catalog_part(mb, list(np.asarray(xb) + g * n), qb)
    row = []
    for k in range(100):
        w.step(1)
        if k in (0, 1, 2, 4, 9, 19, 49, 99):
            v = np.array(w.velocities())[1]
            row.append("%d:%.2e/%.2e" % (k + 1, np.linalg.norm(v[:3]), np.linalg.norm(v[3:])))
    print("gap %.3g  " % g + " ".join(row))
if os.environ.get("ROWS"):
    for g in gaps:
        w = legophys.World.from_catalog_part(me, xyz=[0, 0, 0], wxyz=qe)
        w.add_catalog_part(mb, list(np.asarray(xb) + g * n), qb)
        for t in range(int(os.environ["ROWS"])):
            w.step(1)
            rs = w.cached_pile_contact_geometry()
            print("gap %.3g tick %d rows %d" % (g, t + 1, len(rs)))
            for r in rs:
                imp = np.array(r["solver_impulse_world_ns"])
                print("   gap_nm %.3f elig %s imp_n %.3e imp_t %.3e" % (
                    r["signed_gap_m"] * 1e9, r["solver_eligible"], imp @ n,
                    np.linalg.norm(imp - (imp @ n) * n)), {k: v for k, v in r.items() if k not in (
                        "solver_impulse_world_ns", "point_body1_m", "pair", "subshapes")})
