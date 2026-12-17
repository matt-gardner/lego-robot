"""Bake a jaw-hull decomposition into a legophys robot file (no MuJoCo; replaces the env-only prototype
LEGOPHYS_JAW_HULLS of helper/physics-a2/jaw-hulls ea20e25 with the same semantics).

    python rust/legophys/robot/apply_jaw_hulls.py BASE.json HULLS.json OUT.json

HULLS.json: {"_justification": "...", "<link>": {"drop": [leaf...], "hulls": [[[x, y, z], ...], ...]}} in the link frame
(m). For each link the listed leaves of description.links[link] are replaced IN PLACE by the first len(drop) hulls
(leaf indices - and so description.allowed self-contact pairs - are kept); further hulls are appended. Keys starting
with "_" are metadata. Inertials, kinematics, sites and mjcf_source are untouched (collision only). Provenance records
the base file and hull file sha256 and the justification; OUT.sha256 is written beside OUT.
"""
import hashlib, json, sys
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def apply(base: Path, hulls: Path, out: Path):
    raw, hraw = base.read_bytes(), hulls.read_bytes()
    doc, over = json.loads(raw), json.loads(hraw)
    links = doc["description"]["links"]
    summary = {}
    for key, o in over.items():
        if key.startswith("_"):
            continue
        link = int(key)
        geoms = links[link]
        drop, hl = list(o["drop"]), list(o["hulls"])
        if len(hl) < len(drop):
            raise ValueError(f"link {link}: fewer hulls than dropped leaves")
        if any(k < 0 or k >= len(geoms) for k in drop) or len(set(drop)) != len(drop):
            raise ValueError(f"link {link}: bad drop list {drop}")
        mk = lambda v: {"pose": {"xyz": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}, "kind": "mesh", "size": [0.0, 0.0, 0.0],
                        "vertices": [[float(c) for c in p] for p in v]}
        replaced = [geoms[k]["kind"] for k in drop]
        it = iter(hl)
        for k in drop:
            geoms[k] = mk(next(it))
        geoms.extend(mk(v) for v in it)
        summary[str(link)] = {"replaced_leaves": drop, "replaced_kinds": replaced, "hulls": len(hl), "leaves_now": len(geoms)}
    doc["provenance"]["jaw_hulls"] = {"base_robot_file_sha256": sha(raw), "hulls_file": hulls.name, "hulls_sha256": sha(hraw),
                                     "justification": over.get("_justification", ""), "applied": summary,
                                     "tool": "robot/apply_jaw_hulls.py"}
    blob = json.dumps(doc, allow_nan=False, indent=1, sort_keys=True).encode()   # the converter's format
    out.write_bytes(blob)
    Path(str(out) + ".sha256").write_text(f"{sha(blob)}  {out.name}\n")
    return summary, sha(blob)


if __name__ == "__main__":
    s, h = apply(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(s, indent=1)); print("sha256", h)
