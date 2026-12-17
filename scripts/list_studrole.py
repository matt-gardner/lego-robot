"""Derive list-v26-studrole-r2.json: list-v26 with every manifest replaced by its
stud-tagged r2 twin (verified: r2 minus role/primitive == the list's exact manifest).
usage: python scripts/list_studrole.py LIST.json R2_DIR OUT_DIR OUT_LIST.json"""
import hashlib, json, sys
from pathlib import Path

lst, r2, outd, outl = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
if outl.exists():
    raise SystemExit(f"{outl} exists")
d = json.loads(lst.read_text())
n_tag = 0
for it in d["parts"]:
    raw = Path(it["manifest"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == it["manifest_sha256"], it["part_id"]
    m = json.loads(raw)
    t = json.loads((r2 / f"{it['part_id']}.json").read_text())
    strip = [{k: v for k, v in s.items() if k not in ("role", "primitive")} for s in t["shapes"]]
    if strip != m["shapes"] or {k: v for k, v in t.items() if k != "shapes"} != {k: v for k, v in m.items() if k != "shapes"}:
        raise SystemExit(f"{it['part_id']}: r2 differs from the list manifest beyond role tags")
    if t == m:
        continue
    text = json.dumps(t).encode()
    h = hashlib.sha256(text).hexdigest()
    p = outd / it["part_id"] / f"{h[:20]}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text)
    it["manifest"], it["manifest_sha256"] = str(p), h
    n_tag += 1
d["note"] = (d.get("note") or "") + f" | studrole-r2: {n_tag} manifests stud-tagged (role/primitive only; geometry identical to {lst.name})"
outl.write_text(json.dumps(d, indent=1))
print("tagged manifests", n_tag, "of", len(d["parts"]))
