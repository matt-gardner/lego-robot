"""Summarize a v12h batch: generator check failures, gate results, per-pile max horizontal speed."""
import json, sys, collections
from pathlib import Path
import numpy as np

out = {}
for run in sys.argv[1:]:
    run = Path(run)
    gen_fail = collections.Counter(); gen_pass = 0; seeds = 0; rows = []
    for sd in sorted(run.glob("seed_*/")):
        seeds += 1
        att = [json.loads(l) for l in open(sd / "attempts.jsonl")] if (sd / "attempts.jsonl").exists() else []
        if not att:
            gen_fail["no_attempt_record"] += 1; continue
        a = att[-1]
        if a.get("passed"):
            gen_pass += 1
        else:
            for k, v in a.get("checks", {}).items():
                if not v: gen_fail[k] += 1
        for g in sd.glob("*/gate-ejection.json"):
            j = json.load(open(g))
            rows.append({"pile": str(g.parent.relative_to(run)), "passed_generator": bool(a.get("passed")), **j})
    acc = json.load(open(run / "accepted.json"))
    hs = np.array([r["hspeed"] for r in rows]) if rows else np.zeros(0)
    out[str(run)] = {
        "seeds": seeds, "generator_pass": gen_pass, "generator_failed_checks": dict(gen_fail),
        "hard_motion_rejected": len(acc["rejected_hard_motion"]), "ejection_rejected": len(acc["rejected_ejection"]),
        "post_accept_rejected": len(acc.get("rejected_post_accept", [])), "accepted": acc["accepted"] if isinstance(acc["accepted"], int) else len(acc["accepted"]),
        "max_hspeed_piles": len(hs),
        "max_hspeed_p10_p50_p90_max": [round(float(np.percentile(hs, q)), 3) for q in (10, 50, 90, 100)] if len(hs) else None,
        "max_hspeed_buckets": {b: int(((hs > lo) & (hs <= hi)).sum()) for b, lo, hi in
                               [("<=0.5", -1, .5), ("0.5-1", .5, 1), ("1-2", 1, 2), ("2-3", 2, 3), (">3", 3, 1e9)]},
        "per_pile": sorted(rows, key=lambda r: -r["hspeed"]),
    }
print(json.dumps(out, indent=1))
