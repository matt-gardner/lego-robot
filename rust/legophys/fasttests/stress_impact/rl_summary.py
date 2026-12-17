"""RL-rest summary over piles complete in all combos. usage: rl_summary.py [files...] -> prints JSON
Chatter (coordinator definition): any body whose 30 fps pose path in any 1 s window of the last 5 s exceeds
1 mm (translation) or 0.1 rad (rotation). Per-tick path and solver speed peaks are diagnostics only."""
import json, glob, collections, sys
C = {}
for f in sorted(glob.glob("rl-rest/0612a-*.jsonl") + glob.glob("rl-rest/0613-*.jsonl")):
    for r in map(json.loads, open(f)):
        C[(r["pile"], r["native"], r["mode"])] = r
combos = sorted({(n, m) for _, n, m in C})
piles = sorted({p for p, _, _ in C if all((p, n, m) in C for n, m in combos)})
out = {"n_piles_complete": len(piles), "combos": {}}
for n, m in combos:
    R = [C[(p, n, m)] for p in piles]; k = len(R) or 1
    frac = lambda f: round(sum(1 for r in R if f(r)) / k, 3)
    out["combos"][f"{n}-{m}"] = {
        **{f"net>0.1mm@{t}": frac(lambda r, t=t: r[t]["max_net_mm"] > 0.1) for t in ("1s", "5s", "30s")},
        **{f"net>1mm@{t}": frac(lambda r, t=t: r[t]["max_net_mm"] > 1) for t in ("1s", "5s", "30s")},
        "lost_or_out": frac(lambda r: len(r["lost_or_out"]) > 0),
        "CHATTER_30fps_last5s(>1mm/s or >0.1rad/s)": frac(lambda r: r["last5s"]["fps30_max_trans_path_per_s_mm"] > 1 or r["last5s"]["fps30_max_rot_path_per_s_rad"] > 0.1),
        "chatter_trans_only": frac(lambda r: r["last5s"]["fps30_max_trans_path_per_s_mm"] > 1),
        "chatter_rot_only": frac(lambda r: r["last5s"]["fps30_max_rot_path_per_s_rad"] > 0.1),
        "diag_solver_speed>1mm/s_last5s": frac(lambda r: r["last5s"]["max_lin_speed_mm_s"] > 1),
        "diag_solver_spin>0.1rad/s_last5s": frac(lambda r: r["last5s"]["max_ang_speed_rad_s"] > 0.1),
        "median_max_net_30s_mm": sorted(r["30s"]["max_net_mm"] for r in R)[len(R) // 2] if R else None,
        "worst5_net30": sorted([(round(r["30s"]["max_net_mm"], 3), r["pile"].split("/")[-2], r["30s"]["net_part"]) for r in R], reverse=True)[:5],
        "worst5_fps30_path": sorted([(round(r["last5s"]["fps30_max_trans_path_per_s_mm"], 3), round(r["last5s"]["fps30_max_rot_path_per_s_rad"], 4), r["pile"].split("/")[-2]) for r in R], reverse=True)[:5],
    }
print(json.dumps(out, indent=1))
