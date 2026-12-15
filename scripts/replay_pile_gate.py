"""Cold-replay a recorded pile spawn plan on the current engine and apply the unchanged gates.

Spawn-instant overlaps are reported separately (artefacts of cold replay).
"""
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native
import hashlib

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402
import minimise_overlap_failure as m  # noqa: E402

pile_json, pieces = Path(sys.argv[1]), sys.argv[2]
pile = json.loads(pile_json.read_text())
raw, listing, parts, native, _ = b.load_list(pile["pile_eligible_list"]["path"], pieces_dir=pieces, engine_override=True)
plan = pile["plan"]
w, ids = m.replay(parts, plan, list(range(len(plan))), pile["simulated_s"] - 1.)
w.configure_settlement(1., max_motion_m=1e-4)
w.step(round(1. / w.dt))
s = w.settlement(criterion="path")
c = w.current_contacts()
deep = min(c, key=lambda x: x[2]) if c else (0, 0, 0.)
inv = {v: k for k, v in ids.items()}
name = lambda i: "table" if i == 0 else plan[inv[i]]["part_id"]
print(json.dumps({"engine": legophys.__version__, "native_sha256": hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest(),
                  "pile": str(pile_json), "original_deepest_overlap_mm": pile["deepest_overlap_mm"],
                  "original_worst_path_mm": pile["settlement"]["worst_path_m"] * 1e3,
                  "replay_settled": s["settled"], "replay_worst_path_mm": s["worst_path_m"] * 1e3,
                  "replay_worst_part": name(s["worst_index"] + 1) if s.get("worst_index") is not None else None,
                  "replay_deepest_overlap_mm": -deep[2] * 1e3, "replay_deepest_pair": [name(deep[0]), name(deep[1])],
                  "replay_overlaps_gt_1mm": [[name(a), name(b_), round(-g * 1e3, 3)] for a, b_, g in c if g < -1e-3]}, indent=1))
