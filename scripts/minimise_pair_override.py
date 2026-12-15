import sys
sys.path.insert(0, "/workspace/lego-piles-rebuild/scripts")
import build_large_catalog_piles as b  # noqa: E402
import minimise_overlap_failure as m  # noqa: E402
import json  # noqa: E402

pile_path, pieces, ida, idb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
pile = json.load(open(pile_path))
raw, listing, parts, native, _ = b.load_list(pile["pile_eligible_list"]["path"], pieces_dir=pieces, engine_override=True)
plan = pile["plan"]
a, bb = ida - 1, idb - 1
keep = m.minimise(parts, plan, a, bb, pile["simulated_s"], 1e-3)
out = {"source_pile": pile_path, "engine": native, "target_pair": [plan[a]["part_id"], plan[bb]["part_id"]],
       "minimal_others": None if keep is None else [plan[i] | {"index": i} for i in keep],
       "target_entries": [plan[i] | {"index": i} for i in (a, bb)], "total_s": pile["simulated_s"]}
if keep is not None:
    w, ids = m.replay(parts, plan, keep + [a, bb], pile["simulated_s"])
    out["minimal_overlap_mm"] = m.pair_overlap(w, ids, a, bb) * 1e3
print(json.dumps(out, indent=1))
