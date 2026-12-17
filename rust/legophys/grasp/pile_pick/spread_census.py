"""Graspable-part census before and after 1, 2, 3 spread pushes (spread_push.py) per pile.
LEDGER=1 (needs a ledger wheel): A's WorkEnergy accumulator over every push tick (system dE <= W_arm, static <= 0).
usage: ROBOT_FILE=... spread_census.py LISTFILE OUT.jsonl [start end]"""
import json, os, sys, time, hashlib
import legophys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "fasttests"))
ROOT = os.environ.get("PILE_ROOT", "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/").rstrip("/") + "/"
OPEN_FRAC = float(os.environ.get("OPEN_FRAC", "0.3"))
piles = [l.strip() for l in open(sys.argv[1]) if l.strip()]
a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(piles))
for rel in piles[a:b]:
    t0 = time.time()
    os.environ["PILE"] = ROOT + rel; os.environ.setdefault("ARM_DT", "0.002")
    import importlib, pile_pick, pick_plan, spread_push
    importlib.reload(pile_pick); importlib.reload(pick_plan); importlib.reload(spread_push)
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
    doc = json.loads(pile_pick.ROBOT.read_text())
    lim = np.asarray(w.arm_limits()); op = lim[5, 0] + OPEN_FRAC * (lim[5, 1] - lim[5, 0])

    def census():
        P = np.asarray(w.poses())
        cv, nv = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999)
        ct, nt = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op)
        return dict(vertical=nv["graspable"], tilted=nt["graspable"], total=nv["graspable"] + nt["graspable"], rules=nv)
    res = dict(pile=rel, census=[census()], pushes=[])
    acc = None
    if os.environ.get("LEDGER") == "1":
        from work_energy_window import WorkEnergy
        acc = WorkEnergy(w)
    hook = (lambda w_, pre: acc.pre(w_) if pre else acc.post(w_)) if acc else None
    for k in range(3):
        rp = spread_push.push(w, robot, doc, texts, k, on_tick=hook)
        res["pushes"].append(rp)
        res["census"].append(census())
    if acc:
        r = acc.report()
        res["energy"] = {k_: r[k_] for k_ in ("system_ok", "system_excess_uJ", "W_arm_uJ", "dE_uJ", "static_ok", "worst_static_work_uJ",
                                              "part_part_ok", "W_proj_total_uJ", "closure_residual_max_uJ")}
    res["wall_s"] = time.time() - t0
    rf = os.environ.get("ROBOT_FILE", "")
    res["robot_file"] = rf
    res["robot_sha256"] = hashlib.sha256(open(rf, "rb").read()).hexdigest() if rf else None
    res["legophys"] = legophys.__version__
    open(sys.argv[2], "a").write(json.dumps(res) + "\n")
    print(rel.split("/")[1], [c["total"] for c in res["census"]], [(p.get("status"), p.get("moved_gt1mm"), len(p.get("off_table", []))) for p in res["pushes"]],
          res.get("energy"), flush=True)
