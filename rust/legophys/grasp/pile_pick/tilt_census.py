"""Tilted-approach grasp census: vertical-only vs with tilt (tilt_plan.plan_approach) per pile.
usage: ROBOT_FILE=... PILE_ROOT=... tilt_census.py LISTFILE OUT.jsonl [start end]"""
import json, os, sys, time, hashlib, collections
import legophys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = os.environ["PILE_ROOT"].rstrip("/") + "/"
OPEN_FRAC = float(os.environ.get("OPEN_FRAC", "0.3"))
PITCHES = tuple(int(x) for x in os.environ.get("PITCHES", "0,15,30,45,60").split(","))
piles = [l.strip() for l in open(sys.argv[1]) if l.strip()]
a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(piles))
for rel in piles[a:b]:
    t0 = time.time()
    os.environ["PILE"] = ROOT + rel; os.environ.setdefault("ARM_DT", "0.002")
    import importlib, pile_pick, pick_plan, tilt_plan
    importlib.reload(pile_pick); importlib.reload(pick_plan); importlib.reload(tilt_plan)
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
    doc = json.loads(pile_pick.ROBOT.read_text())
    lim = np.asarray(w.arm_limits()); op = lim[5, 0] + OPEN_FRAC * (lim[5, 1] - lim[5, 0])
    P = np.asarray(w.poses())
    recs, cnt = tilt_plan.plan_approach(w, robot, doc, P, texts, pj["plan"], op, PITCHES)
    _, nv = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999)
    v = sum(r["vertical"] == "ok" for r in recs)
    new = [r for r in recs if r["vertical"] != "ok" and r["tilted"]]
    res = dict(pile=rel, pitches=PITCHES, vertical=v, with_tilt=v + len(new), plan_targets_vertical=nv["graspable"],
               new_by_vertical_rule=dict(collections.Counter(r["vertical"] for r in new)),
               new_by_pitch=dict(collections.Counter(r["tilted"]["pitch_deg"] for r in new)),
               vertical_fail=dict(collections.Counter(r["vertical"] for r in recs if r["vertical"] != "ok")),
               skipped=cnt, records=recs, wall_s=time.time() - t0)
    rf = os.environ.get("ROBOT_FILE", "")
    res["robot_file"] = rf
    res["robot_sha256"] = hashlib.sha256(open(rf, "rb").read()).hexdigest() if rf else None
    res["legophys"] = legophys.__version__; res["legophys_config"] = getattr(legophys, "CONFIG", None)
    open(sys.argv[2], "a").write(json.dumps(res) + "\n")
    print(rel, "vertical", v, "(plan_targets", nv["graspable"], ") with_tilt", res["with_tilt"], res["new_by_vertical_rule"], res["new_by_pitch"],
          f"{res['wall_s']:.0f}s", flush=True)
