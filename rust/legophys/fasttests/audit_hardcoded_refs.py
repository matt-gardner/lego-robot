"""Re-derive the hard-coded (non-coulomb_ref) Rapier references with each scene's own setup and duration:
drop_cube_50mm rest penetration (0.0015 mm), drop_rebound_corner_on_brick worst ratio (0.0385),
v26_s524_5259_whole_pile_creep mover (0.099 in details / 0.07 in coulomb_ref)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracles, oracle_geom
from lp_scene import Scene, box, TABLE_Z, DT

out = {"geom_tol": oracle_geom.TOL}
# drop_cube_50mm: 8 mm cube from 50 mm, 400 ticks, rest penetration at the end
h, drop = 0.004, 0.05
sc = Scene(); sc.add(box("cube", [h, h, h]), [0, 0, TABLE_Z + h + drop])
fr = oracles.rapier_run(sc, 400, fixed=(), record_every=400, extra={"friction_model": "coulomb"})
out["drop_cube_50mm_rest_pen_mm"] = float(-(fr[-1]["bodies"][0][2] - TABLE_Z - h) * 1e3)
# drop_rebound: same cases as the scene
import drop_rebound as d
rows = [d.run_rapier(p, hh, "corner", "3001") for p in ("3008", "3245a") for hh in (0.2, 0.45)]
out["drop_rebound_corner_rapier_coulomb_worst"] = max(r["trans_ratio"] for r in rows if r)
out["drop_rebound_rows"] = rows
# s524 whole pile
import audit_refs
v, p = audit_refs.whole_pile("ecb9252_mid12000_seed_00524.json", 36)
out["v26_s524_mover_mm"] = v; out["v26_s524_params"] = p
print(json.dumps(out, default=float))
