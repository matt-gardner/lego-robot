"""Offline: run the production COLD gate (30 s, path 0.5 mm / rot 0.05 rad / net 1 mm, pile.json poses, zero
velocity, rim) on piles written by ANOTHER engine build, with the currently installed legophys. Read-only on run
data (no sidecars written); results go to OUT.jsonl. usage: cross_engine_cold.py OUT.jsonl PILE_DIR..."""
import json, os, sys
from pathlib import Path
os.environ.update(POST_ACCEPT_SECONDS="30", POST_ACCEPT_PATH_MM="0.5", POST_ACCEPT_ROT_RAD="0.05",
                  POST_ACCEPT_REJECT_MM="1.0", POST_ACCEPT_FLAG_MM="0.1", POST_ACCEPT_COLD="1")
sys.path.insert(0, str(Path(__file__).parent))
import post_accept_gate as G

KEYS = ("rejected", "rejected_path", "rejected_rot", "max_net_mm", "max_window_path_mm", "max_window_rot_rad",
        "worst_part", "window_path_worst_part", "window_rot_worst_part")


def one(d):
    d = Path(d)
    p = json.loads((d / "pile.json").read_text())
    r = G.continue_and_measure(G.cold_world(p), p)
    old = G.decide(json.loads((d / (G.sidecar_name()[:-5] + "-cold.json")).read_text()))
    return {"pile": str(d), "written_by": p["engine"]["native_sha256"][:12], "run_native": G.native[:12],
            "pose_err_m": r.pop("_initial_pose_err_m"), "new": {k: r.get(k) for k in KEYS},
            "old": {k: old.get(k) for k in KEYS}}


if __name__ == "__main__":
    out = Path(sys.argv[1]); assert not out.exists(), "refusing to overwrite"
    import multiprocessing as mp
    with mp.Pool(min(8, len(sys.argv) - 2)) as pool, out.open("w") as f:
        for r in pool.imap(one, sys.argv[2:]):
            f.write(json.dumps(r) + "\n"); f.flush()
            n, o = r["new"], r["old"]
            print(Path(r["pile"]).parent.name, "old", o["rejected"], round(o["max_net_mm"], 2), round(o["max_window_rot_rad"], 3),
                  "-> new", n["rejected"], round(n["max_net_mm"], 2), round(n["max_window_path_mm"], 2), round(n["max_window_rot_rad"], 3), n["worst_part"], flush=True)
