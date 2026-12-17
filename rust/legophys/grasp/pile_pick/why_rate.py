"""Why are uncovered parts not plan-feasible at the fixed placement? For a state (pile.json placement or START_POSES npy),
classify every uncovered grippable part: out_of_reach (centre radius outside pick_plan.REACH), lean_away (tilted >= 10 deg
with the up axis leaning AWAY from the base or more than PLANE_TOL out of the arm plane), else 'planner' (would go to IK/
swept/patch checks). usage: PILE=... STATE=state.npy [EXCLUDE=..] why_rate.py"""
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_plan, dense_tilt
from pile_pick import shape_points, world_points, exposure, quat_rot
pile = Path(os.environ["PILE"]); pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
P = np.load(os.environ["STATE"]); EX = set(int(x) for x in os.environ.get("EXCLUDE", "").split(",") if x)
wp = world_points(P, [shape_points(t) for t in texts]); w, robot = dense_tilt._robot()
out = {"out_of_reach": 0, "lean_away_or_off_plane": 0, "flat_in_reach": 0, "tilted_in_plane_in_reach": 0, "not_grippable": 0}
for i in range(len(P)):
    if i in EX or exposure(i, wp, margin=0.003, depth=0.0)[0]:
        continue
    R = quat_rot(P[i][3:]); k = int(np.argmax(np.abs(R[2, :]))); u = R[:, k] * np.sign(R[2, k])
    ext = np.ptp(np.asarray(shape_points(texts[i])), axis=0)
    if not any(ext[a] <= pick_plan.MAX_GRASP_WIDTH for a in range(3) if a != k):
        out["not_grippable"] += 1; continue
    c = (wp[i].min(0) + wp[i].max(0)) / 2; r = float(np.hypot(c[0], c[1]))
    if not (pick_plan.REACH[0] <= r <= pick_plan.REACH[1]):
        out["out_of_reach"] += 1; continue
    tilt = math.degrees(math.acos(min(1.0, u[2])))
    if tilt < 10:
        out["flat_in_reach"] += 1; continue
    t = dense_tilt.arm_plane_dir(w, robot, np.r_[c[:2], 0.03]); tow = -(c[:2] - dense_tilt.BASE_XY) / np.linalg.norm(c[:2] - dense_tilt.BASE_XY)
    t = t if t @ tow > 0 else -t
    uh = u[:2] / np.linalg.norm(u[:2]); off_plane = math.degrees(math.asin(min(1.0, abs(float(uh[0] * t[1] - uh[1] * t[0]))))) * math.sin(math.radians(tilt))
    if float(uh @ t) < 0 or off_plane > pick_plan.PLANE_TOL_DEG:
        out["lean_away_or_off_plane"] += 1
    else:
        out["tilted_in_plane_in_reach"] += 1
print(json.dumps(out))
