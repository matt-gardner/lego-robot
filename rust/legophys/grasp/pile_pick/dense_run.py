"""Dense-pile pick driver: place the production pile so TARGET sits at radius R_TARGET from the arm base on the line
from the pile centre through the target (pile beyond the target, i.e. the target is on the near edge), choose the
nearest clear reachable goal, then run pp_record.  The pile placement is a scene choice (OFFX/OFFY translate pile +
rim rigidly); no pile pose is altered.
usage: PILE=<pile dir> TARGET=i [R_TARGET=0.2] [SIDE=near|far] python dense_run.py OUT.npz  (other env -> pp_record)"""
import json, os, sys, runpy
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pile_pick import shape_points, world_points

d = Path(os.environ["PILE"]); T = int(os.environ["TARGET"])
pj = json.loads((d / "pile.json").read_text())
P = np.asarray(pj["final_poses_xyzwxyz"], float)
texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
wp = world_points(P, [shape_points(t) for t in texts])
cen = np.vstack(wp)[:, :2].mean(0); p = wp[T][:, :2].mean(0)
dv = (p - cen) / max(np.linalg.norm(p - cen), 1e-9)
if "OFFX" not in os.environ:
    r = float(os.environ.get("R_TARGET", "0.20"))
    sgn = -1.0 if os.environ.get("SIDE", "near") == "near" else 1.0
    off = sgn * r * dv - p if os.environ.get("SIDE", "near") == "near" else r * dv - p
    os.environ["OFFX"], os.environ["OFFY"] = f"{off[0]:.5f}", f"{off[1]:.5f}"
off = np.array([float(os.environ["OFFX"]), float(os.environ.get("OFFY", 0))])
if "GOAL" not in os.environ:
    import pick_plan
    P2 = P.copy(); P2[:, :2] += off
    tgt = p + off
    cands = pick_plan.goal_candidates(P2, texts, tgt, clear=0.06)
    # prefer goals ~70-120 mm from the target (short transport, outside the pile)
    cands.sort(key=lambda gc: abs(np.linalg.norm(gc[0] - tgt) - 0.09))
    g = cands[0][0]
    os.environ["GOAL"] = f"{g[0]:.4f},{g[1]:.4f}"
import pile_pick as _pp
_pp.OFFSET[:] = [off[0], off[1], 0.0]       # pile_pick read OFFX at import, before it was set here
print("dense_run: OFFX", os.environ["OFFX"], "OFFY", os.environ.get("OFFY"), "GOAL", os.environ["GOAL"], flush=True)
sys.argv = ["pp_record.py", sys.argv[1]]
runpy.run_path(str(HERE / "pp_record.py"), run_name="__main__")
