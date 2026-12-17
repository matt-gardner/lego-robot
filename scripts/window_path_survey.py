"""Measure 1 s sliding-window path metrics (30 fps) for every accepted pile of a run, without touching the run:
sidecars go to OUT/<batch>/<seed>.json. Uses post_accept_gate.measure() unchanged (duration from POST_ACCEPT_SECONDS).
--cross-build: continue snapshots written by another build on the RUNNING build (the gate itself always refuses this);
each record then carries both snapshot_native_sha256 and the running native_sha256.
usage: POST_ACCEPT_PATH_MM=1e9 POST_ACCEPT_ROT_RAD=1e9 python window_path_survey.py RUN OUT WORKERS [--cross-build]"""
import json, sys
from pathlib import Path
from multiprocessing import get_context
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/lego-v13/scripts")
RUN, OUT, W = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
CROSS = "--cross-build" in sys.argv
import post_accept_gate as g
assert g.USE_PATH, "set POST_ACCEPT_PATH_MM/ROT_RAD (e.g. 1e9) to enable window metrics"
RUNNING = g.native


def one(d):
    tgt = OUT / d.parent.parent.name / f"{d.parent.name}.json"
    tgt.parent.mkdir(parents=True, exist_ok=True)
    g.sidecar_name = lambda: str(tgt)  # absolute path: d / abs == abs, so nothing is written inside the run
    snap = json.loads((d / "pile.json").read_text())["engine"]["native_sha256"]
    if CROSS:
        g.native = snap  # passes the same-build check and the cache key; corrected in the record below
    r = g.measure(d)
    if CROSS:
        r.update(native_sha256=RUNNING, snapshot_native_sha256=snap, cross_build=True)
        tgt.write_text(json.dumps(r, indent=1))
    return {"batch": d.parent.parent.name, "pile": d.parent.name + "/" + d.name, "net_mm": r["max_net_mm"],
            "win_path_mm": r["max_window_path_mm"], "win_rot_rad": r["max_window_rot_rad"],
            "path_part": r["window_path_worst_part"], "rot_part": r["window_rot_worst_part"],
            "running_native": RUNNING[:12], "snapshot_native": snap[:12], "seconds": g.SECONDS}


if __name__ == "__main__":
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} not empty; refusing (cached sidecars from another build/mode would be reused)")
    dirs = []
    for b in sorted(RUN.glob("batch_*")):
        for e in json.loads((b / "accepted.json").read_text())["accepted"]:
            dirs.append(b / e["pile"])
    with get_context("fork").Pool(W) as pool:
        rows = list(pool.imap(one, dirs))
    (OUT / "survey.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "piles")
