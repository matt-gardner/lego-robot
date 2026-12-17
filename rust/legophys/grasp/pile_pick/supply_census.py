"""Target-supply census: vertical planner (plan_targets) + tilted extension (plan_tilted) per pile, no execution.
usage: ROBOT_FILE=... supply_census.py LISTFILE OUT.jsonl"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = os.environ.get("PILE_ROOT", "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/").rstrip("/") + "/"
OPEN_FRAC = float(os.environ.get("OPEN_FRAC", "0.3"))
for rel in [l.strip() for l in open(sys.argv[1]) if l.strip()]:
    os.environ["PILE"] = ROOT + rel; os.environ.setdefault("ARM_DT", "0.002")
    import importlib, pile_pick, pick_plan
    importlib.reload(pile_pick); importlib.reload(pick_plan)
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
    P = np.asarray(w.poses()); lim = np.asarray(w.arm_limits()); op = lim[5, 0] + OPEN_FRAC * (lim[5, 1] - lim[5, 0])
    doc = json.loads(pile_pick.ROBOT.read_text())
    cv, nv = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999)
    ct, nt = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op)
    r = dict(pile=rel, vertical=nv, tilted=nt, vertical_targets=[(c["part"], c["target"]) for c in cv],
             tilted_targets=[dict(part=c["part"], target=c["target"], tilt_deg=c["tilt_deg"], tilt_json=c["tilt_json"]) for c in ct])
    open(sys.argv[2], "a").write(json.dumps(r) + "\n")
    print(rel.split("/")[1], "vertical", nv["graspable"], "tilted", nt["graspable"], nt, flush=True)
