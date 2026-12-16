"""Summarize window_path_survey outputs: percentiles, reject counts, chatter and rotation-dominated cases.
usage: survey_summary.py DIR [DIR ...]   (writes DIR/summary.txt and prints)"""
import json, sys
from pathlib import Path
import numpy as np

PATH_T = (0.05, 0.1, 0.2, 0.5, 1, 2)
ROT_T = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
for d in map(Path, sys.argv[1:]):
    R = [json.loads(l) for l in (d / "survey.jsonl").read_text().splitlines()]
    p = np.array([r["win_path_mm"] for r in R]); q = np.array([r["win_rot_rad"] for r in R]); n = np.array([r["net_mm"] for r in R])
    L = [f"{d.name}: {len(R)} piles, {R[0].get('seconds', '?')} s, running {R[0].get('running_native', '?')}, "
         f"snapshots {R[0].get('snapshot_native', '?')}"]
    for nm, a in (("win_path_mm", p), ("win_rot_rad", q), ("net_mm", n)):
        L.append(f"  {nm} p50/p90/p95/p99/max " + " / ".join(f"{v:.4g}" for v in np.percentile(a, [50, 90, 95, 99, 100])))
    L.append("  extra rejects by window path (mm): " + ", ".join(f">{t:g}:{int((p > t).sum())}" for t in PATH_T))
    L.append("  extra rejects by window rotation (rad): " + ", ".join(f">{t:g}:{int((q > t).sum())}" for t in ROT_T))
    L.append("  extra rejects by net (mm): " + ", ".join(f">{t:g}:{int((n > t).sum())}" for t in (0.1, 0.5, 1, 2)))
    # chatter: substantial in-window path while net stays small
    ch = [r for r in R if r["win_path_mm"] > 0.5 and r["net_mm"] < 0.5]
    L.append(f"  chatter (window path > 0.5 mm, net < 0.5 mm): {len(ch)} " + str([(r['pile'].split('/')[0], round(r['win_path_mm'], 3), round(r['net_mm'], 3)) for r in ch][:10]))
    # rotation-dominated: rotation reject at 0.02 rad while translation stays under 0.2 mm
    rd = sorted((r for r in R if r["win_rot_rad"] > 0.02 and r["win_path_mm"] < 0.2), key=lambda r: -r["win_rot_rad"])
    L.append(f"  rotation-dominated (rot > 0.02 rad, path < 0.2 mm): {len(rd)} " + str([(r['pile'].split('/')[0], r['rot_part'], round(r['win_rot_rad'], 4), round(r['win_path_mm'], 3)) for r in rd][:12]))
    top = sorted(R, key=lambda r: -r["win_path_mm"])[:5]
    L.append("  top window path: " + str([(r['pile'].split('/')[0], r['path_part'], round(r['win_path_mm'], 3), round(r['net_mm'], 3)) for r in top]))
    txt = "\n".join(L)
    (d / "summary.txt").write_text(txt + "\n"); (d / "summary.txt").chmod(0o644); (d / "survey.jsonl").chmod(0o644)
    print(txt)
