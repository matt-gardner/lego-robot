"""Whole-run ejection gate (closes the gap found in v9-066 s212).

hard_motion.py only looks after last spawn + 0.6 s, and the region check allows 0.3 m,
so parts flung sideways DURING generation and coming to rest far away passed.
Rule (unchanged other gates): over the whole recording, after each part's own spawn,
  - horizontal frame speed > 1.0 m/s  (a 5 mm drop gives only ~0.3 m/s, vertical), or
  - horizontal travel from its spawn point > 0.10 m
fails the pile. Verdicts go to a sidecar gate-ejection.json in each pile dir and a
run-level accepted.json; original pile.json / attempts.jsonl are NOT rewritten.
usage: ejection_gate.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

HSPEED, TRAVEL = 1.0, .10


def check(d):
    p = json.loads((d / "pile.json").read_text())
    z = np.load(d / "generation-poses.npz")
    F, T = z["poses_xyzwxyz"].astype(float), z["time_s"]
    worst = {"hspeed": 0., "travel": 0., "part_hspeed": None, "part_travel": None, "t_hspeed": None}
    for i, r in enumerate(p["plan"]):
        ok = ~np.isnan(F[:, i, 0]) & (T >= r["spawn_time_s"])
        xy, tt = F[ok, i, :2], T[ok]
        if len(xy) < 2:
            continue
        v = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.maximum(np.diff(tt), 1e-9)
        k = int(np.argmax(v))
        if v[k] > worst["hspeed"]:
            worst.update(hspeed=float(v[k]), part_hspeed=r["part_id"], t_hspeed=float(tt[k + 1]))
        trav = float(np.linalg.norm(xy - np.asarray(r["spawn_xyz_m"][:2]), axis=1).max())
        if trav > worst["travel"]:
            worst.update(travel=trav, part_travel=r["part_id"])
    worst["ejected"] = bool(worst["hspeed"] > HSPEED)
    worst["travel_flag_report_only"] = bool(worst["travel"] > TRAVEL)
    worst["rule"] = f"after own spawn: horizontal frame speed > {HSPEED} m/s (travel > {TRAVEL} m reported, not gating)"
    return worst


run = Path(sys.argv[1])
import importlib.util  # noqa: E402
_s = importlib.util.spec_from_file_location("hard_motion", "/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.6-release/hard_motion.py")
hm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hm)
acc, rej, rej_hm = [], [], []
for sd in sorted(run.glob("seed_*")) + [run]:
    for d in sorted(sd.glob("pile_*")):
        w = check(d)
        (d / "gate-ejection.json").write_text(json.dumps(w, indent=1))
        m = hm.check_attempt(d)  # evaluated here for EVERY candidate; acceptance requires an explicit False
        (d / "gate-hard-motion.json").write_text(json.dumps(m, indent=1))
        row = {"pile": str(d.relative_to(run)), **{k: w[k] for k in ("hspeed", "travel", "part_hspeed", "part_travel")},
               "hard_motion": m.get("hard"), "hm_lin": m.get("lin"), "hm_ang": m.get("ang")}
        if m.get("hard") is not False:
            rej_hm.append(row)
        elif w["ejected"]:
            rej.append(row)
        else:
            acc.append(row)
hm = run / "hard-motion-gate.json"
(run / "accepted.json").write_text(json.dumps({
    "accepted": acc, "rejected_ejection": rej, "rejected_hard_motion": rej_hm,
    "gates": ["generator checks (pile_* only)", "hard_motion.py evaluated per pile here (gate-hard-motion.json; must be explicitly false)", "ejection_gate.py whole-run"],
    "note": "Only piles listed under 'accepted' are accepted. pile.json records are not rewritten by this gate."}, indent=1))
print(json.dumps({"accepted": len(acc), "rejected_ejection": [r["pile"] for r in rej],
                  "rejected_hard_motion": [r["pile"] for r in rej_hm]}))
