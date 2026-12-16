#!/usr/bin/env python3
"""Summarize a pile production run: per-batch gate counts, generator failure checks, rim contacts,
spawn heights and (if present) the fast-test engine/physical labels. Writes <run>/SUMMARY.json and SUMMARY.md.
Usage: summarize_pile_run.py <run_dir> [--triage <fasttests triage dir>]"""
import argparse, collections, glob, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--triage", type=Path, default=None)
a = ap.parse_args()
ENGINE_LABELS = {"SHARED_ENGINE", "ENGINE", "BLOWUP"}
batches, tot = [], collections.Counter()
for b in sorted(a.run.glob("batch_*"), key=lambda p: int(re.search(r"batch_(\d+)", p.name).group(1))):
    acc = json.loads((b / "accepted.json").read_text())
    gen, fails, rim = collections.Counter(), {}, []
    for f in sorted(b.glob("seed_*/*/pile.json")):
        p = json.loads(f.read_text())
        bad = [k for k, v in p["checks"].items() if not v]
        gen["pass" if p["passed"] else "fail"] += 1
        if bad: fails[f.parent.parent.name] = bad
        rim += [(f.parent.parent.name, r["part_id"]) for r in (p.get("rim_contact_parts") or [])]
    rej = {k: [r["pile"].split("/")[0] for r in acc.get(k, [])]
           for k in ("rejected_hard_motion", "rejected_ejection", "rejected_post_accept")}
    sh = json.loads((b / "spawn-heights.json").read_text()) if (b / "spawn-heights.json").exists() else None
    labels = {}
    if a.triage:
        rp = next(iter(a.triage.glob(f"headline-*{b.name}/report.jsonl")), None)
        if rp:
            for line in rp.read_text().splitlines():
                r = json.loads(line)
                labels["seed_%05d" % int(re.search(r"seed_(\d+)", r["state"]).group(1))] = r["label"]
    row = {"batch": b.name, "gates": len(acc["gates"]), "seeds": sum(gen.values()), "generator_pass": gen["pass"],
           "generator_fail": gen["fail"], "generator_fail_checks": fails, **{k: v for k, v in rej.items()},
           "accepted": len(acc["accepted"]), "rim_contacts": rim, "spawn_heights": sh, "triage_labels": labels,
           "engine_attributable_labelled": sorted(s for s, l in labels.items() if l in ENGINE_LABELS)}
    batches.append(row)
    for k in ("seeds", "generator_fail", "accepted"): tot[k] += row[k]
    for k in rej: tot[k] += len(rej[k])
    tot["rim_contacts"] += len(rim)
out = {"run": str(a.run), "totals": dict(tot), "batches": batches,
       "note": "triage labels are fast-test's (authoritative); blow-ups may be listed separately in its blowups.json"}
(a.run / "SUMMARY.json").write_text(json.dumps(out, indent=1))
md = [f"# {a.run.name}", "", f"Totals: {dict(tot)}", "",
      "| batch | gates | seeds | gen fail | hard_motion | ejection | post_accept | accepted | rim | engine (labelled) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in batches:
    md.append(f"| {r['batch']} | {r['gates']} | {r['seeds']} | {r['generator_fail']} | {len(r['rejected_hard_motion'])} | "
              f"{len(r['rejected_ejection'])} | {len(r['rejected_post_accept'])} | {r['accepted']} | {len(r['rim_contacts'])} | "
              f"{', '.join(r['engine_attributable_labelled']) or '-'} |")
(a.run / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
