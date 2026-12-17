"""Per-part stud coverage: stud features in the converter's native primitives vs
manifest cylinders tagged role "stud".
usage: OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/stud_coverage.py TAGGED_MANIFEST_DIR OUT.json
A stud feature = a native primitive whose source_primitive contains a top-stud
primitive (stud.dat, stud2.dat, stud2a.dat, stud3.dat, stud3a.dat), counting
merged columns ("a+b") once per stud component."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from so101 import rust_catalog_general as G  # noqa: E402

TOP = ("stud.dat", "stud2.dat", "stud2a.dat")   # stud3* = underside pin, stud4* = underside tube: not tops
NON_TOP = ("stud3", "stud4", "stud.dat", "stud2.dat", "stud2a.dat")
SRC = G.Source(Path("/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw"))
d, out = Path(sys.argv[1]), Path(sys.argv[2])
rows, tot = {}, Counter()
for f in sorted(d.glob("*.json")):
    m = json.loads(f.read_text())
    if not isinstance(m, dict) or m.get("schema") != "rust-catalog-part-v1":
        continue
    pid = m["part_id"]
    _, prims, deps = SRC.flatten_with_cylinders(pid)
    other = sorted(x for x in deps if x.startswith("p/stud") and not Path(x).name.startswith(NON_TOP))
    kinds = Counter()
    for p in prims:
        comps = str(p.get("source_primitive", "")).split("+")
        for c in comps:
            if c in TOP:
                why = ("plain" if c == "stud.dat" and p.get("_stud") else
                       "hollow" if c != "stud.dat" else
                       "merged_column" if len(comps) > 1 else "scaled")
                kinds[f"{c}:{why}"] += 1
    total = sum(kinds.values())
    tagged = sum(s.get("role") == "stud" for s in m["shapes"])
    rows[pid] = {"stud_features": total, "tagged": tagged, "by_kind": dict(kinds), "other_stud_primitives_not_native": other}
    for x in other:
        tot["other:" + x] += 1
    tot.update(kinds); tot["_total"] += total; tot["_tagged"] += tagged
out.write_text(json.dumps({"summary": dict(tot), "parts": rows}, indent=1))
print(json.dumps(dict(tot)))
print("parts with studs", sum(r["stud_features"] > 0 for r in rows.values()),
      "fully tagged", sum(r["stud_features"] > 0 and r["tagged"] == r["stud_features"] for r in rows.values()),
      "partly", sum(0 < r["tagged"] < r["stud_features"] for r in rows.values()),
      "none", sum(r["stud_features"] > 0 and r["tagged"] == 0 for r in rows.values()))
