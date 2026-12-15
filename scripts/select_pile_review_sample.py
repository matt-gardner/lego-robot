"""Stratified, extreme-biased selection of pile attempts for review/rendering.

Strata (Matt's rule): a few ordinary piles plus over-weighted extremes: largest,
worst overlap, closest to the settle gate, heaviest part, most unusual part
(largest collision extent). Each pick records why it was chosen.
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
per = int(sys.argv[2]) if len(sys.argv) > 2 else 2
manifest = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else None
rows = []
for d in sorted(root.glob("pile_*")) + sorted(root.glob("failed_attempt_*")):
    p = json.loads((d / "pile.json").read_text())
    pieces = root / "pieces"
    masses, extents = [], []
    for r in p["plan"]:
        m = json.loads((pieces / f"{r['part_id']}.json").read_text())
        masses.append(m["inertial"]["mass_kg"])
    s = p["settlement"]
    rows.append({"dir": d.name, "acceptance": p.get("acceptance"), "parts": len(p["plan"]),
                 "deepest_overlap_mm": p["deepest_overlap_mm"],
                 "gate_ratio": s.get("worst_path_m", 0) / 1e-4,
                 "max_part_mass_kg": max(masses),
                 "heaviest_part": p["plan"][int(np.argmax(masses))]["part_id"]})
picks = {}


def take(key, reverse, label, n=per):
    for r in sorted(rows, key=lambda r: r[key], reverse=reverse)[:n]:
        picks.setdefault(r["dir"], {**r, "reasons": []})["reasons"].append(label)


take("parts", True, "largest")
take("deepest_overlap_mm", True, "worst_overlap")
# closest to gate from either side: smallest |log ratio|
for r in sorted(rows, key=lambda r: abs(np.log10(max(r["gate_ratio"], 1e-6))))[:per]:
    picks.setdefault(r["dir"], {**r, "reasons": []})["reasons"].append("closest_to_settle_gate")
take("max_part_mass_kg", True, "heaviest_part")
rng = np.random.default_rng(0)
ordinary = [r for r in rows if r["dir"] not in picks]
for i in rng.permutation(len(ordinary))[:max(1, per // 2)]:
    r = ordinary[i]
    picks.setdefault(r["dir"], {**r, "reasons": []})["reasons"].append("ordinary_random")
out = {"schema": "pile-review-sample-v1", "root": str(root), "population": len(rows),
       "rule": "stratified, extreme-biased (largest, worst overlap, closest to settle gate, heaviest part) + ordinary",
       "picks": list(picks.values())}
(root / "review-sample.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
