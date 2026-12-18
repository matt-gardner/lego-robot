"""Sequential clearing of one dense pile at ONE fixed rigid placement (yaw chosen before any pick):
plan on the current state (dense_fixed) -> pick the highest plan-feasible target (dense_run/pp_record) -> the run's end
state (all poses, at rest after the 1 s rest phase; velocities restart at 0) becomes the next start -> re-plan.
Stops when nothing is plan-feasible, after MAX_FAILS consecutive failed picks, or after MAX_PICKS attempts.
usage: PILE=... PILE_YAW_DEG=... ROBOT_FILE=... dense_seq.py OUTDIR"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
MAX_PICKS = int(os.environ.get("MAX_PICKS", "6")); MAX_FAILS = int(os.environ.get("MAX_FAILS", "2"))
log = out / "seq.jsonl"
start, exclude, fails, pre_aborts = None, [], 0, 0
for k in range(MAX_PICKS + int(os.environ.get("MAX_PRE_ABORTS", "8"))):
    if k - pre_aborts >= MAX_PICKS:
        break
    env = dict(os.environ, EXCLUDE=",".join(map(str, exclude)))
    if start:
        env["START_POSES"] = start
    else:
        env.pop("START_POSES", None)
    plan_f = out / f"plan{k}.jsonl"
    subprocess.run([sys.executable, str(HERE / "dense_fixed.py"), str(plan_f)], env=env, check=True)
    plan = json.loads(plan_f.read_text().splitlines()[-1])
    if not plan["ok"]:
        open(log, "a").write(json.dumps(dict(step=k, stop="no_feasible_target", grippable=plan["grippable"])) + "\n"); break
    c = plan["ok"][0]; T = c["target"]
    env.update(TARGET=str(T), OFFX=repr(plan["OFFX"]), OFFY=repr(plan["OFFY"]), PILE_YAW_DEG=repr(plan["PILE_YAW_DEG"]))
    env.pop("TILT_JSON", None); env.pop("HEADING_IDX", None); env.pop("GOAL", None)
    if c.get("tilt_json"):
        env["TILT_JSON"] = c["tilt_json"]
    else:
        env["HEADING_IDX"] = str(c["heading_idx"])
    npz = out / f"pick{k}_t{T}.npz"
    with open(out / f"pick{k}_t{T}.log", "w") as fh:
        subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), str(npz)], env=env, stdout=fh, stderr=subprocess.STDOUT)
    if not npz.exists():
        # aborted before any motion (e.g. place_unreachable, reorient_unreachable): no trajectory, nothing moved, so it
        # is not a failed pick; exclude the target and try the next feasible one (bounded by MAX_PRE_ABORTS)
        open(log, "a").write(json.dumps(dict(step=k, target=T, part=c["part"], status="no_npz (aborted before motion)")) + "\n")
        exclude.append(T); pre_aborts += 1
        if pre_aborts >= int(os.environ.get("MAX_PRE_ABORTS", "8")):
            break
        continue
    d = np.load(npz, allow_pickle=True); r = json.loads(str(d["result"]))
    rec = dict(step=k, target=T, part=c["part"], placed=r.get("placed"), picked=r.get("picked"), xy_mm=r.get("final_xy_error_mm"),
               up_face_tilt=r.get("final_up_face_tilt_deg"), release=(r.get("release_check") or {}).get("outcome"),
               neighbours_gt1mm=r["neighbours"]["n_final_gt_1mm"], neighbours_max_mm=r["neighbours"]["final_disp_mm_max"], wall_s=r.get("wall_s"))
    open(log, "a").write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    exclude.append(T)
    start = str(out / f"state{k + 1}.npy"); np.save(start, d["bodies"][-1])
    fails = 0 if r.get("placed") else fails + 1
    if fails >= MAX_FAILS:
        break
