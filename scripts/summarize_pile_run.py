#!/usr/bin/env python3
"""Summarize a pile production run: per-batch gate counts, generator failure checks, rim contacts,
spawn heights and (if present) the fast-test engine/physical labels. Writes <run>/SUMMARY.json and SUMMARY.md.
Usage: summarize_pile_run.py <run_dir> [--triage <fasttests triage dir>]"""
import argparse, collections, glob, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--triage", type=Path, default=None)
ap.add_argument("--labels", type=Path, default=None,
                help="extra fast-test labels, lines '<seed> <LABEL> ...' ('#' comments); later lines override --triage")
ap.add_argument("--out", type=Path, default=None, help="output directory (default: the run dir)")
ap.add_argument("--overwrite", action="store_true", help="replace an existing SUMMARY.json/md")
a = ap.parse_args()
OUT = a.out or a.run
if not a.overwrite and ((OUT / "SUMMARY.json").exists() or (OUT / "SUMMARY.md").exists()):
    raise SystemExit(f"{OUT}/SUMMARY.* exists; pass --overwrite or --out")
EXTRA = {}
if a.labels:
    for line in a.labels.read_text().splitlines():
        f = line.split("#")[0].split()
        if len(f) >= 2 and f[0].isdigit():
            EXTRA["seed_%05d" % int(f[0])] = f[1]
COLD_SIDE = "gate-post-accept-30s-path30fps-cold.json"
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
    labels.update({s: l for s, l in EXTRA.items() if (b / s).is_dir()})
    pa = acc.get("rejected_post_accept", [])
    cold_on = any("cold rebuild" in g for g in acc["gates"])
    split = {"warm_and_cold": [r["pile"].split("/")[0] for r in pa if r.get("post_accept_rejected_warm") and r.get("post_accept_rejected_cold")],
             "cold_only": [r["pile"].split("/")[0] for r in pa if r.get("post_accept_rejected_cold") and not r.get("post_accept_rejected_warm")]}
    split["warm_only"] = [s for s in rej["rejected_post_accept"] if s not in split["warm_and_cold"] + split["cold_only"]]
    retro = []  # warm-only-gate batches: accepted piles whose (retroactive) cold sidecar would reject; report-only
    if not cold_on:
        for e in acc["accepted"]:
            c = b / e["pile"] / COLD_SIDE
            if c.exists():
                r = json.loads(c.read_text())
                if r["max_net_mm"] > 1 or r.get("max_window_path_mm", 0) > .5 or r.get("max_window_rot_rad", 0) > .05:
                    retro.append(e["pile"].split("/")[0])
    row = {"batch": b.name, "cold_pass": cold_on, "post_accept_split": split, "retro_cold_would_reject": retro, "gates": len(acc["gates"]), "seeds": sum(gen.values()), "generator_pass": gen["pass"],
           "generator_fail": gen["fail"], "generator_fail_checks": fails, **{k: v for k, v in rej.items()},
           "accepted": len(acc["accepted"]), "rim_contacts": rim, "spawn_heights": sh, "triage_labels": labels,
           "engine_attributable_labelled": sorted(s for s, l in labels.items() if l in ENGINE_LABELS),
           # compute budget (exact launchers): seeds stopped at the generation wall-time cap; neither physics rejects nor
           # part of the acceptance denominator ("seeds" counts only seeds that produced a pile.json)
           "budget_exceeded": sorted(f.parent.name for f in b.glob("seed_*/BUDGET_EXCEEDED.json"))}
    batches.append(row)
    tot["budget_exceeded"] += len(row["budget_exceeded"])
    for k in ("seeds", "generator_fail", "accepted"): tot[k] += row[k]
    for k in rej: tot[k] += len(rej[k])
    for k, v in split.items(): tot["post_accept_" + k] += len(v)
    tot["retro_cold_would_reject"] += len(retro)
    tot["engine_attributable_labelled"] += len(row["engine_attributable_labelled"])
    tot["rim_contacts"] += len(rim)
out = {"run": str(a.run), "totals": dict(tot), "batches": batches,
       "note": "triage labels are fast-test's (authoritative); blow-ups may be listed separately in its blowups.json"}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "SUMMARY.json").write_text(json.dumps(out, indent=1))
md = [f"# {a.run.name}", "", f"Totals: {dict(tot)}", "",
      "| batch | gates | cold | seeds | gen fail | hard_motion | ejection | post_accept (warm+cold / cold-only / warm-only) | retro cold | accepted | rim | engine (labelled) | budget_exceeded |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in batches:
    s = r["post_accept_split"]
    md.append(f"| {r['batch']} | {r['gates']} | {'on' if r['cold_pass'] else 'off'} | {r['seeds']} | {r['generator_fail']} | "
              f"{len(r['rejected_hard_motion'])} | {len(r['rejected_ejection'])} | {len(r['rejected_post_accept'])} "
              f"({len(s['warm_and_cold'])}/{len(s['cold_only'])}/{len(s['warm_only'])}) | {len(r['retro_cold_would_reject'])} | "
              f"{r['accepted']} | {len(r['rim_contacts'])} | {', '.join(r['engine_attributable_labelled']) or '-'} | "
              f"{len(r['budget_exceeded'])}{' (' + ', '.join(r['budget_exceeded']) + ')' if r['budget_exceeded'] else ''} |")
(OUT / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
