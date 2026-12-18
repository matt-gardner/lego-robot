"""Per-target robot base pose search (Matt's ruling, 2026-12-18: reach is a non-issue, the base can be moved; never
reject a target for reach or arm-plane orientation). Equivalent to a rigid pile placement (PILE_YAW_DEG about z, then
OFFX/OFFY) chosen PER TARGET. Search order:
  1. dense_tilt.offsets: placements that put the target at r 0.17-0.23 m, azimuth 0/+-25 deg, with a tilted part's up
     axis leaning toward the base inside the arm plane (flat parts: pile centre beyond the target);
  2. fallback: pile yaw in 15 deg steps x target radius {0.20, 0.17, 0.23, 0.26} m on the +x axis.
The first placement where the planner (plan_tilted / plan_targets, only=[TARGET]) finds a grasp is returned.
Start state: pile.json, or START_POSES_PILE (pile-frame end state of a previous pick).
usage: PILE=.. TARGET=.. [START_POSES_PILE=..] base_search.py [OUT.json]   -> prints one JSON line:
  {"status": "ok", "PILE_YAW_DEG", "OFFX", "OFFY", "TILT_JSON" | "HEADING_IDX", "tried", "stage", ...}
  {"status": "no_feasible_pose", "tried", "why_counts"}"""
import itertools, json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dense_tilt
from pile_pick import shape_points, world_points


def search(T):
    t0 = time.time()
    d = Path(os.environ["PILE"]); pj = json.loads((d / "pile.json").read_text())
    texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    P0 = np.load(os.environ["START_POSES_PILE"]) if os.environ.get("START_POSES_PILE") else np.asarray(pj["final_poses_xyzwxyz"], float)
    tilt, offs = dense_tilt.offsets(P0, texts, T)
    cands = [("aligned", yaw, off) for _, _, yaw, off in offs]
    p = world_points(P0, [shape_points(t) for t in texts])[T][:, :2].mean(0)
    for yd, r in itertools.product(range(0, 360, 15), (0.20, 0.17, 0.23, 0.26)):
        yaw = math.radians(yd); c, s_ = math.cos(yaw), math.sin(yaw)
        pr = np.array([c * p[0] - s_ * p[1], s_ * p[0] + c * p[1]])
        cands.append(("yaw_grid", yaw, np.array([r, 0.0]) - pr))
    why = {}
    for k, (stage, yaw, off) in enumerate(cands):
        out, cnt = dense_tilt.plan_one(T, yaw, off)
        for w_ in cnt.get("why", []):
            why[w_[3]] = why.get(w_[3], 0) + 1
        if out:
            c = out[0]
            rec = dict(status="ok", target=T, part=pj["plan"][T]["part_id"], stage=stage, tried=k + 1,
                       PILE_YAW_DEG=repr(math.degrees(yaw)), OFFX=repr(float(off[0])), OFFY=repr(float(off[1])),
                       tilt_deg=round(tilt, 1), wall_s=round(time.time() - t0, 1))
            if c.get("tilt_json"):
                rec["TILT_JSON"] = c["tilt_json"]
            else:
                rec["HEADING_IDX"] = str(c["heading_idx"])
            return rec
    return dict(status="no_feasible_pose", target=T, part=pj["plan"][T]["part_id"], tried=len(cands), why_counts=why,
                wall_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    rec = search(int(os.environ["TARGET"]))
    s = json.dumps(rec)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(s + "\n")
    print(s, flush=True)
