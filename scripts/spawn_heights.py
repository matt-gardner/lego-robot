"""Spawn-height distribution for piles: origin z and lowest-point (bottom) height above the table at spawn,
plus the drop = bottom minus the settled surface under it is by construction 5 mm (not recomputed here).
usage: spawn_heights.py RUN_DIR [RUN_DIR...]   (scans */pile.json and */*/pile.json)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as g  # noqa: E402

for run in map(Path, sys.argv[1:]):
    files = sorted(run.glob("seed_*/*_attempt_*/pile.json")) + sorted(run.glob("seed_*/pile_*/pile.json")) \
        + sorted(run.glob("*/pile.json"))
    org, bot = [], []
    cache = {}
    for f in files:
        p = json.loads(f.read_text())
        pieces = f.parent.parent / "pieces"
        for q in p["plan"]:
            pid = q["part_id"]
            if pid not in cache:
                cache[pid] = g.shape_points((pieces / f"{pid}.json").read_text())
            pts = cache[pid] @ g.rot(np.asarray(q["spawn_wxyz"])).T
            org.append(q["spawn_xyz_m"][2] - g.TABLE_Z)
            bot.append(q["spawn_xyz_m"][2] + pts[:, 2].min() - g.TABLE_Z)
    org, bot = np.asarray(org), np.asarray(bot)
    print(json.dumps({"run": str(run), "piles": len(files), "spawns": len(org),
                      "origin_gt_0p1m": int((org > .1).sum()), "origin_gt_0p2m": int((org > .2).sum()),
                      "bottom_gt_0p1m": int((bot > .1).sum()), "bottom_gt_0p2m": int((bot > .2).sum()),
                      "bottom_p50_p90_p99_max_m": [round(float(x), 4) for x in np.percentile(bot, [50, 90, 99, 100])],
                      "origin_max_m": round(float(org.max()), 4)}))
