"""Interior pick driver: interior_go.py PILE OUTDIR [GRASP_ONLY]
Plans the pile at the fixed 0.25 m placement (dense_fixed; yaw PILE_YAW_DEG, default 0), keeps plan-feasible targets
that are interior per interior_scan (rests on parts, >= 30 mm inside the footprint hull, >= 3 neighbours within
10 mm), and runs dense_run on them in order until one is placed (or picked+held for GRASP_ONLY). Writes OUTDIR/go.jsonl."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
pile, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PILE=str(pile))
env.setdefault("PILE_CX", "0.25")
interior = {}
for l in open(os.environ.get("INTERIOR_JSONL", "/tmp/dpo/interior40.jsonl")):
    r = json.loads(l)
    if r["pile"] == str(pile):
        interior = {c["i"]: c for c in r["interior"]}
plan_f = out / "plan.jsonl"
if not plan_f.exists():
    subprocess.run([sys.executable, str(HERE / "dense_fixed.py"), str(plan_f)], env=env, check=True)
plan = json.loads(plan_f.read_text().splitlines()[-1])
cands = [c for c in plan["ok"] if c["target"] in interior]
log = open(out / "go.jsonl", "a")
log.write(json.dumps(dict(n_ok=len(plan["ok"]), n_interior_ok=len(cands), interior_ok=[(c["target"], c["part"]) for c in cands])) + "\n"); log.flush()
for c in cands[:int(os.environ.get("MAX_TRIES", "3"))]:
    T = c["target"]
    e = dict(env, TARGET=str(T), OFFX=repr(plan["OFFX"]), OFFY=repr(plan["OFFY"]), PILE_YAW_DEG=repr(plan["PILE_YAW_DEG"]))
    for k in ("TILT_JSON", "HEADING_IDX", "GOAL"):
        e.pop(k, None)
    if c.get("tilt_json"):
        e["TILT_JSON"] = c["tilt_json"]
    else:
        e["HEADING_IDX"] = str(c["heading_idx"])
    npz = out / f"t{T}.npz"
    with open(out / f"t{T}.log", "w") as fh:
        subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), str(npz)], env=e, stdout=fh, stderr=subprocess.STDOUT)
    rec = dict(target=T, part=c["part"], interior=interior[T], tilted=bool(c.get("tilt_json")))
    if npz.exists():
        r = json.loads(str(np.load(npz, allow_pickle=True)["result"]))
        rec.update(picked=r.get("picked"), placed=r.get("placed"), grasp_pass=r.get("grasp_pass"), xy=r.get("final_xy_error_mm"),
                   up=r.get("final_up_face_tilt_deg"), nb=r.get("neighbours", {}).get("n_final_gt_1mm"),
                   nbmax=r.get("neighbours", {}).get("final_disp_mm_max"), release=(r.get("release_check") or {}).get("outcome"),
                   dropped=r.get("dropped_during"), pivot=r.get("pivot_in_grip_deg"))
    else:
        rec["status"] = "no_npz"
    log.write(json.dumps(rec, default=float) + "\n"); log.flush()
    if rec.get("placed") or rec.get("grasp_pass"):
        break
