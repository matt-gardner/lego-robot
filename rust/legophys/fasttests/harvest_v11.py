"""Harvest the data helper's classified 0.6.7 failures (pile-failure-classes-001/v11.json)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harvest
ROOT = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v11-067-list23"
OUT = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest"
d = json.load(open("/mnt/dockyard/lego-robot-data/outputs/pile-failure-classes-001/v11.json"))
rows = sorted([r for r in d["rows"] if r["class"] in ("REAL_MOVER", "CREEP")], key=lambda r: -r["net_mm"])
with open(f"{OUT}/hv11.jsonl", "a") as f:
    for r in rows:
        pj = os.path.join(ROOT, r["pile"], "pile.json")
        sp = os.path.join(OUT, "states", "v11_" + r["pile"].replace("/", "__") + ".json")
        if not os.path.exists(sp):
            harvest.state_from_pile(pj, sp)
        try:
            row = harvest.evaluate(sp, int(r["body_index"]) + 1)  # v11 body_index is 0-based plan index
        except Exception as e:
            row = {"state": sp, "target": r["body_index"], "error": repr(e)[:300]}
        row.update(v11_class=r["class"], v11_part=r["part"], v11_net_mm=r["net_mm"])
        if row.get("name") and row["name"] != r["part"]:
            row["id_mismatch"] = True
        f.write(json.dumps(row) + "\n"); f.flush()
        print(r["pile"], r["part"], r["class"], "net", round(r["net_mm"], 3), "| cold lego", round(row.get("lego_mm", -1), 3),
              "rapier", round(row.get("rapier_mm", -1), 3), row.get("name"), row.get("error", ""), flush=True)
