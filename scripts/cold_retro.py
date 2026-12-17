"""Retroactive COLD pass for an already-gated batch: runs post_accept_gate.measure_cold() on every pile in the batch's
accepted.json and writes ONLY the cold sidecars (<sidecar>-cold.json). accepted.json and all existing files are left
untouched. Uses the same environment rule as the gate (POST_ACCEPT_SECONDS/PATH_MM/ROT_RAD/REJECT_MM/FLAG_MM).
usage: cold_retro.py BATCH_DIR WORKERS   -> prints per-pile lines and a summary; writes BATCH_DIR/cold-retro-summary.json"""
import json, sys
from pathlib import Path
from multiprocessing import get_context
sys.path.insert(0, str(Path(__file__).resolve().parent))
import post_accept_gate as g

B, W = Path(sys.argv[1]), int(sys.argv[2])
if __name__ == "__main__":
    A = json.loads((B / "accepted.json").read_text())
    if not any(x.startswith("post_accept_gate.py") for x in A["gates"]):
        sys.exit("batch has not finished its post-accept gate")
    dirs = [B / e["pile"] for e in A["accepted"]]
    with get_context("fork").Pool(W) as pool:
        rows = []
        for d, c in zip(dirs, pool.imap(g.measure_cold, dirs)):
            row = {"pile": d.parent.name + "/" + d.name, "rejected_cold": c["rejected"], "cold_max_net_mm": c["max_net_mm"],
                   "cold_worst_part": c["worst_part"], "cold_not_fully_at_rest": c["not_fully_at_rest"],
                   "cold_rebuild_pose_err_m": c["cold_rebuild_pose_err_m"]}
            if g.USE_PATH:
                row.update(cold_max_window_path_mm=c["max_window_path_mm"], cold_max_window_rot_rad=c["max_window_rot_rad"],
                           rejected_path=c["rejected_path"], rejected_rot=c["rejected_rot"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    s = {"batch": B.name, "rule": g.gate_name, "cold_sidecar": g.cold_sidecar_name(), "accepted_warm": len(rows),
         "would_reject_cold": [r["pile"] for r in rows if r["rejected_cold"]],
         "would_reject_cold_by": {"net": sum(r["cold_max_net_mm"] > g.REJECT_M * 1e3 for r in rows),
                                  "path": sum(r.get("rejected_path", False) for r in rows),
                                  "rot": sum(r.get("rejected_rot", False) for r in rows)},
         "cold_flagged": sum(r["cold_not_fully_at_rest"] for r in rows), "rows": rows,
         "note": "retroactive; accepted.json unchanged"}
    out = B / "cold-retro-summary.json"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    out.write_text(json.dumps(s, indent=1)); out.chmod(0o644)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}))
