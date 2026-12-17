"""Per-case list of the v13 settle failures still moving on 0.6.13 (for A2): attempt dir, mover (0-based index +
part), generator KE trend (last 5 s of the warm run), 0.6.13 continuation path / KE in both arms, mover leaf kinds.
usage: python a2_list.py RECONCILE_DIR > out.tsv"""
import json, os, sys
R = sys.argv[1]
tr = {json.loads(l)["attempt"]: json.loads(l) for l in open(os.path.join(R, "ke_all.jsonl"))}
b = {json.loads(l)["attempt"]: json.loads(l) for l in open(os.path.join(R, "ke51_0613.jsonl"))}
a = {json.loads(l)["attempt"]: json.loads(l) for l in open(os.path.join(R, "ke51_0612.jsonl"))}
L = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26"
import glob
dirs = {os.path.basename(d): d for d in glob.glob(f"{L}/batch_*/seed_*/failed_attempt_*")}
print("\t".join(["attempt_dir", "mover_index0", "part", "leaf_kinds", "gen_KE_trend_last5s", "gen_KE_first_last_uJ",
                 "0613_cold_from_snapshot_last1s_path_mm", "0613_cold_KE_last_uJ", "0613_crossload_last1s_path_mm",
                 "0612_cold_last1s_path_mm", "moving_on_0613"]))
for k, r in sorted(b.items()):
    d = dirs.get(k); pj = json.load(open(os.path.join(d, "pile.json"))); i = pj["settlement"]["worst_path_index"]
    man = json.load(open(os.path.join(os.path.dirname(d), "pieces", pj["plan"][i]["part_id"] + ".json")))
    kinds = sorted({s["kind"] for s in man.get("shapes", [])})
    c, x = r["cold_from_snapshot"], r["restore_crossload_diagnostic"]
    t = tr.get(k, {}); o = a.get(k, {}).get("cold_from_snapshot", {})
    moving = c["last1s_path_mm"] > 0.1 or x["last1s_path_mm"] > 0.1
    print("\t".join(map(str, [d, i, r["part"], ",".join(kinds), t.get("trend"),
                              f"{t.get('KE_first_bin', float('nan')):.3g}->{t.get('KE_last_bin', float('nan')):.3g}",
                              f"{c['last1s_path_mm']:.4g}", f"{c['KE_bins'][-1]:.3g}", f"{x['last1s_path_mm']:.4g}",
                              f"{o.get('last1s_path_mm', float('nan')):.4g}", moving])))
