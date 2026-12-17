"""s614 long-window probe (coordinator: release blocker). c80b4_s614 end state, 6565 (body 26) nudged x += k*4e-8 m
(the same 20 nudges as the ensemble gate), whole pile cold from poses + velocities, run TICKS (default 2000) ticks.
Records dz(6565) relative to t0 every 25 ticks; reports dz at 1000/1600/2000 and the collapse tick (first tick with
dz < -COLLAPSE_MM, default 1 mm).
usage: python s614_long.py {rapier|lp} TAG K0:K1 [ticks=2000]
  rapier: Rapier-Coulomb (FASTTESTS_GEOM_TOL respected); lp: the legophys in this python.
Writes one JSON line per k to stdout."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lp_scene import Scene
mode, tag = sys.argv[1], sys.argv[2]
k0, k1 = map(int, sys.argv[3].split(":"))
ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
BODY, SCALE, EVERY = 25, 4e-8, 25
COLLAPSE = float(os.environ.get("COLLAPSE_MM", "1.0"))
st = json.load(open(os.path.join(HERE, "states", "c80b4_end_seed_00614.json")))
vel = [b["vel"] for b in st["bodies"]]
for k in range(k0, k1):
    sc = Scene()
    for i, b in enumerate(st["bodies"]):
        p = list(b["pose_xyz_wxyz"])
        if i == BODY:
            p[0] += k * SCALE
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    if mode == "rapier":
        import oracles, oracle_geom
        fr = oracles.rapier_run(sc, ticks, fixed=(), record_every=EVERY, velocities=vel, extra={"friction_model": "coulomb"})
        Z = np.array([f["bodies"][BODY][2] for f in fr]); extra = {"geom_tol": oracle_geom.TOL}
    else:
        import legophys, hashlib
        w = sc.build(); w.set_velocities(vel)
        Z = [np.asarray(w.poses())[BODY, 2]]
        for _ in range(ticks // EVERY):
            w.step(EVERY); Z.append(np.asarray(w.poses())[BODY, 2])
        Z = np.array(Z)
        extra = {"native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]}
    dz = (Z - Z[0]) * 1e3
    tick = np.arange(len(dz)) * EVERY  # frame j ~ tick j*EVERY (Rapier frame 0 = first record)
    at = lambda t: float(dz[min(int(t // EVERY), len(dz) - 1)])
    fall = np.nonzero(dz < -COLLAPSE)[0]
    print(json.dumps({"tag": tag, "k": k, "ticks": ticks, "dz_1000": at(1000), "dz_1600": at(1600), "dz_2000": at(2000),
                      "dz_min": float(dz.min()), "collapse_tick": int(tick[fall[0]]) if len(fall) else None,
                      "dz": [round(float(v), 4) for v in dz], **extra}), flush=True)
