"""Per-pile command-target candidates for piles-rust-v2 (pure geometry on settled poses).

For every part: upright?, anything resting on it?, horizontal clearance to the
nearest other part (world-AABB gap), and whether it lies on the table. These are
*candidates* to seed grasp/push/place choices; they are not task admissions and
do not replace LM image inspection.
"""
import json
import sys
from pathlib import Path

import numpy as np

TABLE_Z = -.003
# PRIVATE: derived from settled poses (a pose oracle). Coordinator-side pile
# selection statistics only; never inside pile dirs or any collector/LM path.
OUT = Path("/mnt/dockyard/lego-robot-data/outputs/pile-target-analysis-v2")


def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def corners(b):
    lo, hi = np.asarray(b)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def annotate(root):
    root = Path(root)
    bounds = {k: v["bounds_m"] for k, v in json.loads((root / "manifest.json").read_text())["parts"].items()}
    summary = []
    for d in sorted(root.glob("pile_*")):
        pile = json.loads((d / "pile.json").read_text())
        poses = np.asarray(pile["final_poses_xyzwxyz"])
        boxes = []
        for row, p in zip(pile["plan"], poses):
            c = corners(bounds[row["part_id"]]) @ rot(p[3:]).T + p[:3]
            boxes.append((c.min(0), c.max(0)))
        rows = []
        for i, (row, p) in enumerate(zip(pile["plan"], poses)):
            lo, hi = boxes[i]
            up = float((rot(p[3:]) @ [0, 0, 1])[2])
            on_top, gaps = [], []
            for j, (lo2, hi2) in enumerate(boxes):
                if j == i:
                    continue
                overlap_xy = np.all(np.minimum(hi[:2], hi2[:2]) - np.maximum(lo[:2], lo2[:2]) > .001)
                if overlap_xy and lo2[2] >= hi[2] - .002:
                    on_top.append(j)
                gaps.append(float(np.max(np.maximum(lo2[:2] - hi[:2], lo[:2] - hi2[:2]))))
            rows.append({"index": i, "part_id": row["part_id"], "xyz_m": p[:3].tolist(),
                         "up_z": up, "upright": up > .99, "inverted": up < -.99,
                         "on_table": bool(lo[2] <= TABLE_Z + .002), "parts_resting_on_it": on_top,
                         "min_xy_aabb_gap_m": min(gaps) if gaps else None})
        free = [r["index"] for r in rows if r["upright"] and not r["parts_resting_on_it"]
                and (r["min_xy_aabb_gap_m"] or 1) > .01]
        out = {"schema": "pile-target-candidates-v1", "pile": d.name, "not_task_admission": True,
               "free_upright_clear_10mm": free, "parts": rows}
        (OUT / f"{d.name}-target-candidates.json").write_text(json.dumps(out, indent=1))
        summary.append((d.name, len(rows), len(free)))
    return summary


if __name__ == "__main__":
    s = annotate(sys.argv[1])
    print(len(s), "piles;", sum(1 for _, _, f in s if f), "with >=1 free upright clear part;",
          "total candidates", sum(f for _, _, f in s))
