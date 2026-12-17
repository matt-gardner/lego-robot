"""Scan one dense pile: every uncovered part (dense_audit) -> part-frame grasp plan (dense_tilt) at the placement that
puts it on an arm plane (radius R_SCAN). One JSON line per target to OUT.
usage: ROBOT_FILE=... PILE=<pile dir> python dense_scan.py OUT.jsonl"""
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dense_audit, dense_tilt

pile = Path(os.environ["PILE"])
rows, n, cen = dense_audit.audit(pile)
pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
P = np.asarray(pj["final_poses_xyzwxyz"], float)
radii = tuple(float(x) for x in os.environ.get("R_SCAN", "0.2").split(","))
for r in sorted(rows, key=lambda r: -r["top_mm"]):
    if not r["grippable"]:
        continue
    t0 = time.time()
    tilt, offs = dense_tilt.offsets(P, texts, r["i"], radii=radii, azimuths=tuple(float(x) for x in os.environ.get("AZ_SCAN", "0").split(",")))
    res = []
    for rr, az, yaw, off in offs:
        out, cnt = dense_tilt.plan_one(r["i"], yaw, off)
        res.append(dict(r=rr, az=az, PILE_YAW_DEG=float(np.degrees(yaw)), OFFX=float(off[0]), OFFY=float(off[1]), ok=bool(out), cand=out[0] if out else None, why=cnt.get("why"),
                        counts={k: v for k, v in cnt.items() if k != "why"}))
        if out:
            break
    rec = dict(pile=str(pile), audit=r, placements=res, ok=any(x["ok"] for x in res), wall_s=time.time() - t0,
               no_placement=not offs)
    with open(sys.argv[1], "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(r["i"], r["part"], "tilt", r["tilt_deg"], "ok", rec["ok"], "no_placement" if not offs else "", flush=True)
