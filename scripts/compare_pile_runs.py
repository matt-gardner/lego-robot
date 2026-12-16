"""Paired comparison of pile runs on the same seeds: accepted counts, per-seed flips, per-pile max
horizontal speed (from gate-ejection.json) median and tail. Only runs whose accepted.json has 4 gates.
usage: compare_pile_runs.py BASE_RUN OTHER_RUN [OTHER_RUN...]"""
import json
import sys
from pathlib import Path

import numpy as np


def load(run):
    run = Path(run)
    a = json.loads((run / "accepted.json").read_text())
    if len(a.get("gates", [])) != 4:
        sys.exit(f"{run}: accepted.json has {len(a.get('gates', []))} gates, need 4")
    acc = {int(e["pile"].split("/")[0][5:]) for e in a["accepted"]}
    seeds = sorted(int(d.name[5:]) for d in run.glob("seed_*") if d.is_dir())
    hs = []
    for d in run.glob("seed_*/*"):
        g = d / "gate-ejection.json"
        if g.exists():
            hs.append(json.loads(g.read_text()).get("max_hspeed", json.loads(g.read_text()).get("hspeed", np.nan)))
    hs = np.asarray([h for h in hs if h is not None], float)
    return acc, seeds, hs


base_acc, base_seeds, base_hs = load(sys.argv[1])
out = []
for other in sys.argv[2:]:
    acc, seeds, hs = load(other)
    out.append({"base": sys.argv[1], "other": other, "seeds": len(seeds), "base_accepted": len(base_acc),
                "other_accepted": len(acc), "gained": sorted(acc - base_acc), "lost": sorted(base_acc - acc),
                "base_hspeed_p50_p90_p99_max": [round(float(x), 3) for x in np.nanpercentile(base_hs, [50, 90, 99, 100])],
                "other_hspeed_p50_p90_p99_max": [round(float(x), 3) for x in np.nanpercentile(hs, [50, 90, 99, 100])],
                "hspeed_piles": [int(np.isfinite(base_hs).sum()), int(np.isfinite(hs).sum())]})
print(json.dumps(out, indent=1))
