"""Count top-stud primitive REFERENCES in each part's LDraw source tree (with
multiplicity, through sub-files), independent of the converter, and compare with
the converter's native stud primitives.
usage: PYTHONPATH=src python scripts/stud_source_scan.py MANIFEST_DIR OUT.json"""
import json, re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from so101 import rust_catalog_general as G  # noqa: E402

ROOT = Path("/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw")
TOP = {"stud.dat", "stud2.dat", "stud2a.dat"}
UNDER = re.compile(r"^stud(3|4)")


def find(name):
    name = name.replace("\\", "/").lower()
    for sub in ("parts", "p", ""):
        p = ROOT / sub / name
        if p.exists():
            return p
    hit = [q for q in ROOT.rglob(Path(name).name) if q.name.lower() == Path(name).name.lower()]
    return hit[0] if hit else None


@lru_cache(None)
def refs(path):
    c = Counter()
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        f = line.split()
        if len(f) >= 15 and f[0] == "1":
            child = " ".join(f[14:]).replace("\\", "/").lower()
            base = Path(child).name
            if base.startswith("stud") and child.startswith(("p/", "")) and not UNDER.match(base) and base not in ("stud4.dat",):
                if base.startswith("stud") and (base in TOP or re.match(r"stud\d*[a-z-]*\.dat", base)):
                    c[base] += 1
                    if base in TOP:
                        continue
            q = find(child)
            if q is not None and not base.startswith("stud"):
                c.update(refs(str(q)))
    return c


SRC = G.Source(ROOT)
d = Path(sys.argv[1]); out = {}
tot = Counter()
for f in sorted(d.glob("*.json")):
    m = json.loads(f.read_text())
    if not isinstance(m, dict) or m.get("schema") != "rust-catalog-part-v1":
        continue
    pid = m["part_id"]
    src = find(f"parts/{pid}.dat") or find(f"{pid}.dat")
    c = refs(str(src)) if src else Counter()
    _, prims, _ = SRC.flatten_with_cylinders(pid)
    native = sum(any(x in TOP for x in str(p.get("source_primitive", "")).split("+")) for p in prims)
    top_refs = sum(v for k, v in c.items() if k in TOP)
    other = {k: v for k, v in c.items() if k not in TOP}
    out[pid] = {"source_top_stud_refs": top_refs, "native_stud_prims": native, "other_stud_refs": other,
                "tagged": sum(s.get("role") == "stud" for s in m["shapes"])}
    tot["refs"] += top_refs; tot["native"] += native
    if top_refs != native or other:
        print(pid, out[pid], flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print("total", dict(tot), "mismatch parts", sum(v["source_top_stud_refs"] != v["native_stud_prims"] for v in out.values()),
      "parts with other stud refs", sum(bool(v["other_stud_refs"]) for v in out.values()))
