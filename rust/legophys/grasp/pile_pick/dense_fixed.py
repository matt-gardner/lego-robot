"""Fixed-placement target selection (coordinator rule for the success rate: the world is NOT moved per target).
The pile sits at ONE placement per pile: yaw 0 (as produced), translated so the pile's xy centroid is at
(PILE_CX, 0) from the world origin (default 0.36 m: near edge inside the reach annulus). Every uncovered grippable
part is planned with the arm-plane tilted planner (plan_tilted; flat parts with plan_targets); a robot picks the ones
that suit the fixed arm. Output: one JSON line per pile with all ok candidates (highest first).
usage: ROBOT_FILE=... PILE=... dense_fixed.py OUT.jsonl"""
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dense_audit, dense_tilt, pick_plan, pile_pick
from pile_pick import shape_points, world_points

pile = Path(os.environ["PILE"])
t0 = time.time()
rows, n, cen = dense_audit.audit(pile)
yaw = float(np.radians(float(os.environ.get("PILE_YAW_DEG", "0"))))
c_, s_ = np.cos(yaw), np.sin(yaw)
off = np.array([float(os.environ.get("PILE_CX", "0.36")), 0.0]) - np.array([c_ * cen[0] - s_ * cen[1], s_ * cen[0] + c_ * cen[1]])
if os.environ.get("FIXED_OFFX") is not None:   # explicit rigid offset (e.g. sparse piles generated for OFFX=+0.22, OFFY=0)
    off = np.array([float(os.environ["FIXED_OFFX"]), float(os.environ.get("FIXED_OFFY", "0"))])
w, robot = dense_tilt._robot()
pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
doc = json.loads(pile_pick.ROBOT.read_text())
lim = np.asarray(w.arm_limits()); op = lim[5, 0] + 0.3 * (lim[5, 1] - lim[5, 0])
P = dense_tilt._place_P(np.asarray(pj["final_poses_xyzwxyz"], float), yaw, off)
if os.environ.get("START_POSES"):
    P = np.load(os.environ["START_POSES"])
EXCLUDE = set(int(x) for x in os.environ.get("EXCLUDE", "").split(",") if x)   # parts already picked and placed
if os.environ.get("START_POSES"):          # re-audit the current state (uncovered parts change as the pile is cleared)
    from pile_pick import exposure, quat_rot
    wp_ = world_points(P, [shape_points(t) for t in texts])
    rows = []
    for i in range(len(P)):
        if i in EXCLUDE or exposure(i, wp_, margin=0.003, depth=0.0)[0]:
            continue
        R_ = quat_rot(P[i][3:]); k_ = int(np.argmax(np.abs(R_[2, :])))
        ext = np.ptp(np.asarray(shape_points(texts[i])), axis=0)
        rows.append(dict(i=i, grippable=any(ext[a] <= pick_plan.MAX_GRASP_WIDTH for a in range(3) if a != k_)))
cands = [r["i"] for r in rows if r["grippable"] and r["i"] not in EXCLUDE]
flat = [i for i in cands if float(np.abs(pile_pick.quat_rot(P[i][3:])[2, :]).max()) >= pick_plan.FLAT_VERTICAL]
tilt = [i for i in cands if i not in flat]
pick_plan.WHY.clear()
o1, c1 = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999, only=flat) if flat else ([], {})
o2, c2 = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op, only=tilt) if tilt else ([], {})
ok = sorted(o1 + o2, key=lambda d: -d["top_mm"])
rec = dict(pile=str(pile), PILE_YAW_DEG=float(np.degrees(yaw)), OFFX=float(off[0]), OFFY=float(off[1]), uncovered=len(rows), grippable=len(cands),
           ok=ok, counts_flat=c1, counts_tilted=c2, why=list(pick_plan.WHY), wall_s=time.time() - t0)
with open(sys.argv[1], "a") as f:
    f.write(json.dumps(rec) + "\n")
print(pile, "grippable", len(cands), "ok", [(d["target"], d["part"]) for d in ok], flush=True)
