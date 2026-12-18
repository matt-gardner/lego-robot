"""Sequential picks with a PER-TARGET robot base pose (Matt's ruling: reach is a non-issue; never reject for reach or
arm-plane orientation). Each step: uncovered grippable parts of the CURRENT pile state (pile frame), highest first ->
base_search for each until one has a feasible base pose -> dense_run with that base pose (PILE_YAW_DEG/OFFX/OFFY, the
start state passed in the pile frame as START_POSES_PILE so the rigid re-placement is exact and recorded) -> the end
state is mapped back to the pile frame (pile_pick.unplace with that run's pose) -> next step.
Per-step records in OUTDIR/seq.jsonl include the base pose; status "no_feasible_pose" when no candidate has one.
usage: PILE=... ROBOT_FILE=... [GRASP_ONLY=1] [TARGETS=i,j (restrict/ordering)] dense_seq_bs.py OUTDIR"""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pile_pick
from pile_pick import shape_points, world_points, exposure, quat_rot
import pick_plan

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
MAX_PICKS = int(os.environ.get("MAX_PICKS", "6")); MAX_FAILS = int(os.environ.get("MAX_FAILS", "2"))
log = out / "seq.jsonl"
pile = Path(os.environ["PILE"]); pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
locs = [shape_points(t) for t in texts]
state = np.asarray(pj["final_poses_xyzwxyz"], float)
state_f = None
done, fails = [], 0
only = [int(x) for x in os.environ.get("TARGETS", "").split(",") if x]
for k in range(MAX_PICKS):
    wp = world_points(state, locs)
    cands = []
    for i in range(len(state)):
        if i in done or exposure(i, wp, margin=0.003, depth=0.0)[0]:
            continue
        R_ = quat_rot(state[i][3:]); k_ = int(np.argmax(np.abs(R_[2, :])))
        ext = np.ptp(locs[i], axis=0)
        if any(ext[a] <= pick_plan.MAX_GRASP_WIDTH for a in range(3) if a != k_):
            cands.append((float(wp[i][:, 2].max()), i))
    order = [i for _, i in sorted(cands, reverse=True)]
    if only:
        order = [i for i in only if i in order]
    chosen = None; tried = []
    for T in order:
        e = dict(os.environ, TARGET=str(T))
        if state_f:
            e["START_POSES_PILE"] = state_f
        else:
            e.pop("START_POSES_PILE", None)
        bs_f = out / f"base{k}_t{T}.json"
        subprocess.run([sys.executable, str(HERE / "base_search.py"), str(bs_f)], env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        bs = json.loads(bs_f.read_text()) if bs_f.exists() else dict(status="base_search_error")
        tried.append((T, bs["status"]))
        if bs["status"] == "ok":
            chosen = (T, bs, e); break
    if chosen is None:
        open(log, "a").write(json.dumps(dict(step=k, stop="no_feasible_pose", candidates=len(order), tried=tried)) + "\n"); break
    T, bs, e = chosen
    for kk in ("TILT_JSON", "HEADING_IDX", "GOAL", "START_POSES"):
        e.pop(kk, None)
    e.update({kk: bs[kk] for kk in ("PILE_YAW_DEG", "OFFX", "OFFY", "TILT_JSON", "HEADING_IDX") if kk in bs})
    npz = out / f"pick{k}_t{T}.npz"
    with open(out / f"pick{k}_t{T}.log", "w") as fh:
        subprocess.run([sys.executable, "-u", str(HERE / "dense_run.py"), str(npz)], env=e, stdout=fh, stderr=subprocess.STDOUT)
    base = dict(PILE_YAW_DEG=bs["PILE_YAW_DEG"], OFFX=bs["OFFX"], OFFY=bs["OFFY"], stage=bs["stage"], tried=bs["tried"])
    if not npz.exists():
        open(log, "a").write(json.dumps(dict(step=k, target=T, part=bs["part"], base_pose=base, status="no_npz (aborted before motion)")) + "\n")
        done.append(T); continue
    d = np.load(npz, allow_pickle=True); r = json.loads(str(d["result"]))
    rec = dict(step=k, target=T, part=bs["part"], base_pose=base, placed=r.get("placed"), picked=r.get("picked"),
               grasp_pass=r.get("grasp_pass"), xy_mm=r.get("final_xy_error_mm"), up_face_tilt=r.get("final_up_face_tilt_deg"),
               release=(r.get("release_check") or {}).get("outcome"), dropped=r.get("dropped_during"),
               neighbours_gt1mm=r["neighbours"]["n_final_gt_1mm"], neighbours_max_mm=r["neighbours"]["final_disp_mm_max"])
    open(log, "a").write(json.dumps(rec, default=float) + "\n"); print(rec, flush=True)
    done.append(T)
    if os.environ.get("GRASP_ONLY") == "1":
        break                                   # grasp-only ends holding the part: no follow-on state
    pile_pick.YAW[0] = math.radians(float(bs["PILE_YAW_DEG"])); pile_pick.OFFSET[:] = [float(bs["OFFX"]), float(bs["OFFY"]), 0.0]
    endw = d["bodies"][-1]; endp = endw.copy()
    for i in range(len(endw)):
        x, q = pile_pick.unplace(endw[i][:3], endw[i][3:]); endp[i, :3] = x; endp[i, 3:] = q
    state = endp; state_f = str(out / f"state{k + 1}_pile.npy"); np.save(state_f, endp)
    fails = 0 if r.get("placed") else fails + 1
    if fails >= MAX_FAILS:
        break
