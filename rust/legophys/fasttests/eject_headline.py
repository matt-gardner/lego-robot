"""Ejection-gate HEADLINE classifier for one rejected pile (gate-ejection.json): rebuild the generation frame just
before the ejection onset (A's gen_replay construction), run 0.4 s cold on legophys and on Rapier-Coulomb
(FASTTESTS_GEOM_TOL respected), compare the ejected part's peak horizontal speed. ENGINE if legophys > 2 x Rapier
and > 1 m/s (the gate), else PHYSICAL.
usage: python eject_headline.py PILE_DIR [lead_s=0.05]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scenes, oracles
from lp_scene import DT
pile = sys.argv[1]; lead = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
g = json.load(open(os.path.join(pile, "gate-ejection.json")))
pj = json.load(open(os.path.join(pile, "pile.json")))
z = np.load(os.path.join(pile, "generation-poses.npz"))
T = z["time_s"]
f = int(np.searchsorted(T, g["t_hspeed"] - lead)) - 1
f = max(0, min(f, len(T) - 2))
names = [p["part_id"] for p in pj["plan"]]
k = names.index(g["part_hspeed"])
sc, vel, _ = scenes._gen_frame_world(pile, f)
n = int(0.4 / DT)
w = sc.build(); w.set_velocities(vel)
lp = 0.0
for _ in range(n):
    w.step(1)
    lp = max(lp, float(np.linalg.norm(np.asarray(w.velocities())[k, :2])))
PGS = int(os.environ.get("FASTTESTS_ORACLE_PGS", "32")); ALE = float(os.environ.get("FASTTESTS_ORACLE_ALE", "0.01"))
extra = {"friction_model": "coulomb"}
if PGS:
    extra["pgs_iterations"] = PGS
    if ALE:
        extra["allowed_linear_error"] = ALE
fr = oracles.rapier_run(sc, n, fixed=(), record_every=1, velocities=vel, extra=extra)
X = np.array([fr_["bodies"][k][:3] for fr_ in fr], float)
ok = np.all(np.isfinite(X), axis=1)
X = X[ok]
rp = float((np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT).max()) if len(X) > 1 else float("nan")
label = ("WARM_ONLY" if lp <= 1.0 else ("ENGINE" if lp > 2 * rp else "PHYSICAL"))
print(json.dumps({"pile": pile, "part": g["part_hspeed"], "gate_hspeed": g["hspeed"], "t_onset": g["t_hspeed"],
                  "frame": f, "frame_t": float(T[f]), "legophys_peak_hspeed": lp, "rapier_coulomb_peak_hspeed": rp,
                  "oracle_pgs_iterations": extra.get("pgs_iterations"), "oracle_allowed_linear_error": extra.get("allowed_linear_error"),
                  "label": label}))
