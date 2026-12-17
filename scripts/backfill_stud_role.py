"""Back-fill catalog stud roles into a NEW catalog revision directory.

usage: OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/backfill_stud_role.py SRC_MANIFESTS_DIR OUT_DIR

For every SRC/*.json manifest: re-derive the part's native primitives with the
current converter (Source.flatten_with_cylinders, LDraw root as batch_general), and tag
each manifest cylinder that is exactly (kind, radius, half length, pose to
1e-12 m) an unscaled, unmerged p/stud.dat primitive (converter flag `_stud`)
with "role": "stud", "primitive": "source/ldraw/p/stud.dat". Nothing else is
touched: the SHA-256 of the manifest with those two keys removed must equal the
SHA-256 of the source manifest re-serialised identically (verified per file;
any mismatch aborts). Writes OUT/<pid>.json, OUT/backfill_receipt.json. The
source directory is never modified."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from so101 import rust_catalog_general as G  # noqa: E402

ROOT = Path("/mnt/dockyard/lego-robot-data/lego-canonical/pieces")   # as scripts/batch_general.py
src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} exists and is not empty: a new revision directory is required")
out.mkdir(parents=True, exist_ok=True)
SRC = G.Source(ROOT / "source/ldraw")


def canon(m):
    return hashlib.sha256(json.dumps(m, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def same(s, p):
    if s["kind"] != p["kind"]:
        return False
    dims = ("radius_m", "half_length_m") if s["kind"] == "cylinder" else \
        ("outer_radius_m", "inner_radius_m", "half_length_m") if s["kind"] == "annular_tube" else None
    return (dims is not None and all(abs(s[k] - p[k]) < 1e-12 for k in dims)
            and np.allclose(s["pose"]["xyz"], p["pose"]["xyz"], atol=1e-12, rtol=0)
            and np.allclose(s["pose"]["quat"], p["pose"]["quat"], atol=1e-12, rtol=0))


receipt = {"source_dir": str(src), "out_dir": str(out), "parts": {}}
for f in sorted(src.glob("*.json")):
    m = json.loads(f.read_text())
    if not isinstance(m, dict) or m.get("schema") != "rust-catalog-part-v1":
        continue
    before = canon(m)
    pid = m["part_id"]
    try:
        _, prims, _ = SRC.flatten_with_cylinders(pid)
    except Exception as e:  # part not derivable: copied untagged, recorded
        prims, err = [], f"{type(e).__name__}: {e}"[:200]
    else:
        err = None
    studs = [p for p in prims if p.get("_stud")]
    tagged = 0
    for s in m["shapes"]:
        hit = next((p for p in studs if same(s, p)), None)
        if hit is not None:
            s["role"] = "stud"; s["primitive"] = "source/ldraw/p/" + hit["source_primitive"]; tagged += 1
    stripped = json.loads(json.dumps(m))
    for s in stripped["shapes"]:
        s.pop("role", None); s.pop("primitive", None)
    if canon(stripped) != before:
        raise SystemExit(f"{pid}: non-role bytes changed")
    cyl = sum(s["kind"] == "cylinder" for s in m["shapes"])
    (out / f.name).write_text(json.dumps(m))
    receipt["parts"][pid] = {"file": f.name, "sha256_src": hashlib.sha256(f.read_bytes()).hexdigest(),
                             "geometry_sha256_unchanged": before, "cylinders": cyl, "stud_primitives": len(studs),
                             "tagged": tagged, "error": err}
    print(pid, "cyl", cyl, "stud prims", len(studs), "tagged", tagged, err or "", flush=True)
(out / "backfill_receipt.json").write_text(json.dumps(receipt, indent=1))
n = receipt["parts"]
print(f"parts {len(n)} tagged parts {sum(v['tagged'] > 0 for v in n.values())} tagged cylinders {sum(v['tagged'] for v in n.values())}"
      f" untagged cylinders {sum(v['cylinders'] - v['tagged'] for v in n.values())} errors {sum(bool(v['error']) for v in n.values())}")
