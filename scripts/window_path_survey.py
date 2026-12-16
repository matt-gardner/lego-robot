"""Measure 1 s sliding-window path metrics (30 fps, 5 s continuation) for every accepted pile of a run, without
touching the run: sidecars go to OUT/<batch>/<seed>.json. Uses post_accept_gate.measure() unchanged.
usage: POST_ACCEPT_PATH_MM=1e9 python window_path_survey.py RUN OUT WORKERS"""
import json, sys, os
from pathlib import Path
from multiprocessing import get_context
sys.path.insert(0, "/workspace/lego-v13/scripts")
sys.argv = sys.argv[:1] + sys.argv[1:]
RUN, OUT, W = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
import post_accept_gate as g
assert g.USE_PATH

def one(d):
    tgt = OUT / d.parent.parent.name / f"{d.parent.name}.json"
    tgt.parent.mkdir(parents=True, exist_ok=True)
    g.sidecar_name = lambda: str(tgt)  # absolute path: d / abs == abs, so nothing is written inside the run
    r = g.measure(d)
    return {"batch": d.parent.parent.name, "pile": d.parent.name + "/" + d.name, "net_mm": r["max_net_mm"],
            "win_path_mm": r["max_window_path_mm"], "win_rot_rad": r["max_window_rot_rad"],
            "path_part": r["window_path_worst_part"], "rot_part": r["window_rot_worst_part"]}

dirs = []
for b in sorted(RUN.glob("batch_*")):
    for e in json.loads((b / "accepted.json").read_text())["accepted"]:
        dirs.append(b / e["pile"])
with get_context("fork").Pool(W) as pool:
    rows = list(pool.imap(one, dirs))
(OUT / "survey.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "piles")
