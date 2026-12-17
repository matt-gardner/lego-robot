"""Post-accept stability gate classifier, matched to scripts/post_accept_gate.py (helper/data/pile-generator-v13-rim):
the gate restores the accepted pile's end world.snapshot (WARM, same build), continues 5 s and rejects if any body's
NET displacement > 1 mm. Here: (1) warm 5 s on this build (reproduces the gate), (2) COLD 5 s on this build from
the snapshot's poses + velocities, (3) Rapier-Coulomb COLD 5 s from the same state. Net displacement per body,
max over bodies (and the worst body's value in Rapier).
Labels: ENGINE = cold legophys net > 1 mm and Rapier holds (< max(1 mm, 0.5 x legophys) on that body is NOT met ->
we require Rapier < 1 mm and < 0.5 x legophys); PHYSICAL = Rapier also > 1 mm (or >= 0.5 x legophys);
WARM_ONLY = cold legophys <= 1 mm (needs the warm solver history).
usage: python stability_headline.py PILE_DIR [seconds=5]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys, oracles
from lp_scene import Scene, DT
pile = sys.argv[1]; S = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
snap = open(os.path.join(pile, "world.snapshot"), "rb").read()
n = int(round(S / DT))
w = legophys.World.restore(snap)
names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
P0, V0 = np.asarray(w.poses()), np.asarray(w.velocities())
w.step(n)
warm = np.linalg.norm(np.asarray(w.poses())[:, :3] - P0[:, :3], axis=1) * 1e3
pieces = os.path.join(os.path.dirname(pile), "pieces")
sc = Scene()
for nm, p in zip(names, P0):
    sc.add(json.load(open(os.path.join(pieces, nm + ".json"))), p[:3], p[3:])
wc = sc.build()
from frozen import state_static_boxes, apply_static_boxes
stb = {"static_boxes": state_static_boxes(w)}
apply_static_boxes(wc, stb)
wc.set_velocities(V0.tolist())
wc.step(n)
cold = np.linalg.norm(np.asarray(wc.poses())[:, :3] - P0[:, :3], axis=1) * 1e3
from frozen import add_static_boxes_to_oracle_scene
fixed = add_static_boxes_to_oracle_scene(sc, stb)
_PGS = int(os.environ.get("FASTTESTS_ORACLE_PGS", "32")); _ALE = float(os.environ.get("FASTTESTS_ORACLE_ALE", "0.01"))
_extra = {"friction_model": "coulomb"}
if _PGS:
    _extra["pgs_iterations"] = _PGS
    if _ALE:
        _extra["allowed_linear_error"] = _ALE
fr = oracles.rapier_run(sc, n, fixed=fixed, record_every=n, velocities=V0.tolist(), extra=_extra)
R = np.array([b[:3] for b in fr[-1]["bodies"][:len(names)]])
rap = np.linalg.norm(R - P0[:, :3], axis=1) * 1e3
i = int(np.argmax(cold))
if cold[i] <= 1.0:
    label = "WARM_ONLY"
elif rap[i] < 1.0 and rap[i] < 0.5 * cold[i]:
    label = "ENGINE"
else:
    label = "PHYSICAL"
iw = int(np.argmax(warm))
if label == "WARM_ONLY" and rap[iw] > 1.0:
    label = "PHYSICAL_WARM"   # cold legophys holds, but Rapier moves the warm-gate body > 1 mm too
print(json.dumps({"pile": pile, "seconds": S, "warm_max_net_mm": float(warm[iw]), "warm_worst": names[iw],
                  "rapier_net_on_warm_worst_mm": float(rap[iw]), "cold_net_on_warm_worst_mm": float(cold[iw]),
                  "cold_max_net_mm": float(cold[i]), "cold_worst": names[i], "rapier_net_on_cold_worst_mm": float(rap[i]),
                  "rapier_max_net_mm": float(rap.max()), "label": label,
                  "oracle_pgs_iterations": _extra.get("pgs_iterations"), "oracle_allowed_linear_error": _extra.get("allowed_linear_error")}))
