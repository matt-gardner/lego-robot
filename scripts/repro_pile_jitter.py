"""Pile-context jitter repro (list-v1, seed 5, 60 parts, body index 49). Native only; no snapshot cross-load."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402

LIST = "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v1.json"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
raw, listing, parts, native, _ = b.load_list(LIST)
target = 49
rng = np.random.default_rng(5)
r = b.build_pile(rng, parts, 60, 16, 20., .07)
ids = [p["part_id"] for p in r["plan"]]
frames = r["frames"]
mv = frames[-31:, target, :3]
tid = target + 1
row = {"list": {"path": LIST, "sha256": hashlib.sha256(raw).hexdigest()},
       "engine": {"version": legophys.__version__, "native_sha256": native},
       "builder": "scripts/build_large_catalog_piles.py build_pile(rng=default_rng(5), count=60, batch=16, settle_s=20, region=0.07)",
       "target_body_index": target, "target_internal_body_id": tid, "target_part_id": ids[target],
       "target_manifest": parts[ids[target]]["manifest"], "target_manifest_sha256": parts[ids[target]]["sha256"],
       "target_final_velocity": r["final_velocities"][target],
       "target_overlaps_internal_ids": [c for c in r["final_overlaps_internal_ids"] if tid in c[:2]],
       "neighbour_part_ids": sorted({ids[(c[0] if c[1] == tid else c[1]) - 1]
                                     for c in r["final_overlaps_internal_ids"] if tid in c[:2] and min(c[:2]) > 0}),
       "all_final_overlaps_internal_ids": r["final_overlaps_internal_ids"],
       "plan": r["plan"], "final_poses_xyzwxyz": r["final_poses_xyzwxyz"], "final_velocities": r["final_velocities"],
       "settlement": r["settlement"],
       "target_last_1s_xyz_m": mv.tolist(), "target_last_1s_frame_times_s": r["frame_times"][-31:].tolist(),
       "deepest_overlap_mm": r["deepest_overlap_mm"],
       "note": "current_contacts reports overlaps only (negative gaps); internal id 0 = table"}
(out / "repro.json").write_text(json.dumps(row, indent=1))
print(json.dumps({k: row[k] for k in ("target_part_id", "deepest_overlap_mm")} | {"settled": r["settlement"]["settled"],
      "worst_index": r["settlement"].get("worst_index")}))
