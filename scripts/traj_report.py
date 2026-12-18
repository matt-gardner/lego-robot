#!/usr/bin/env python3
"""Aggregate a trajectory-collection OUT dir (from collect_trajectories.py). Read-only on piles/; writes only
OUT/INDEX-verified.jsonl (training index: one line per VERIFIED trajectory) and OUT/REPORT.md / REPORT.json, and refuses
to overwrite them without --overwrite.
Report: piles done per shard, attempts, verified, outcome categories, pile stop reasons, verified per pile and per part,
and wall time (sum of pile wall time, median per pile and per attempt, verify share).
usage: traj_report.py OUT [--overwrite]"""
import argparse, collections, json, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()
targets = [a.out / n for n in ("INDEX-verified.jsonl", "REPORT.md", "REPORT.json")]
if not a.overwrite and any(t.exists() for t in targets):
    raise SystemExit("report files exist; pass --overwrite")
run = json.loads((a.out / "RUN.json").read_text())
done = sorted(a.out.glob("piles/*/*/DONE.json"))
partial = sorted(p for p in a.out.glob("piles/*/*") if ".partial-" in p.name)
inprog = sorted(p for p in a.out.glob("piles/*/seed_*") if p.is_dir() and ".partial-" not in p.name and not (p / "DONE.json").exists())
outc, stops, parts_v = collections.Counter(), collections.Counter(), collections.Counter()
walls, seq_walls, ver_walls, per_pile, n_att, n_ver, n_parts = [], [], [], [], 0, 0, 0
with open(targets[0], "w") as idx:
    for d in done:
        s = json.loads(d.read_text())
        stops[s["stop"]] += 1; walls.append(s["wall_s"]); seq_walls.append(s["seq_wall_s"]); n_parts += s["parts"]
        n_att += s["attempts"]; n_ver += s["verified"]; per_pile.append(s["verified"])
        for l in open(d.parent / "traj.jsonl"):
            m = json.loads(l)
            outc[m["failure"] or "verified"] += 1
            if m.get("verify_wall_s"):
                ver_walls.append(m["verify_wall_s"])
            if m["verified"]:
                parts_v[m["part"]] += 1
                idx.write(json.dumps({k: m.get(k) for k in ("command", "batch", "seed", "step", "target", "part", "npz", "placement", "base_pose",
                                                             "legophys_config", "native_sha256", "robot_sha256",
                                                             "harness_commit", "outcome", "verify")}) + "\n")
med = lambda x: round(statistics.median(x), 1) if x else None
rep = dict(run=run["pool"], harness_commit=run["harness_commit"], native=run["native_sha256"][:12], robot=run["robot_sha256"][:12],
           piles_done=len(done), piles_in_progress=len(inprog), partial_dirs_kept=len(partial), parts_in_done_piles=n_parts,
           attempts=n_att, verified=n_ver, verified_per_attempt=round(n_ver / n_att, 3) if n_att else None,
           verified_per_part=round(n_ver / n_parts, 3) if n_parts else None, outcomes=dict(outc), pile_stops=dict(stops),
           verified_per_pile_median=med(per_pile), distinct_parts_verified=len(parts_v),
           wall=dict(pile_sum_h=round(sum(walls) / 3600, 2), pile_median_s=med(walls),
                     per_attempt_median_s=med([w / max(1, json.loads(d.read_text())["attempts"]) for w, d in zip(walls, done)]),
                     verify_sum_h=round(sum(ver_walls) / 3600, 2), verify_median_s=med(ver_walls)))
targets[2].write_text(json.dumps(rep, indent=1))
md = [f"# Trajectory collection report: {a.out}", "", f"pool `{rep['run']}`; harness {rep['harness_commit'][:8]}; native {rep['native']}; robot {rep['robot']}", "",
      "| metric | value |", "|---|---|"]
md += [f"| {k} | {v} |" for k, v in rep.items() if k not in ("run", "harness_commit", "native", "robot")]
targets[1].write_text("\n".join(md) + "\n")
print("\n".join(md))
