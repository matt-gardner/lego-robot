"""Read-only union inventory of the parent-qualified four-command population.

Sources are EXACTLY the seven parent validations named by the coordinator. The
union must reproduce 29 = 11 view + 9 grasp + 5 place + 4 push successes or the
script fails. batch007 is excluded entirely. Splits are read from each world's
original family-freeze.json; nothing is relabelled or admitted.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2")
PV = ROOT / "parent-validation"
SOURCES = ["view101-checkpoint003", "view102103-checkpoint007", "grasp102-checkpoint008",
           "place102-checkpoint009", "push102-segment003-checkpoint011",
           "batch002-view-grasp-prefix001", "batch003B-cohort001"]
EXPECTED = {"view": 11, "grasp": 9, "place": 5, "push": 4}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_of(world):
    f = ROOT / world / "family-freeze.json"
    return json.loads(f.read_text()).get("split") if f.exists() else None


def build():
    rows, sources = [], {}
    load = {}
    for s in SOURCES:
        p = PV / s / "validation.json"
        load[s] = json.loads(p.read_text())
        sources[s] = {"path": str(p), "sha256": sha(p)}

    def add(source, world, command, phrase, status, q=None, contract=None, extra=None):
        rows.append({"source_validation": source, "world": world, "command": command, "phrase": phrase,
                     "status": status, "split": split_of(world), "qualification_sha256": q,
                     "contract_samples_sha256": contract, **(extra or {})})

    v = load["view101-checkpoint003"]
    add("view101-checkpoint003", "seed-101", v["command_id"], "view", "success",
        v["qualification_sha256"], v["contract_samples_sha256"])
    for pk in load["view102103-checkpoint007"]["new_packets"]:
        add("view102103-checkpoint007", f"seed-{pk['seed']}", None, "view", "success",
            pk["qualification_sha256"], pk.get("contract_sha256"), {"recorded_split": pk.get("split")})
    for s, phrase in (("grasp102-checkpoint008", "grasp"), ("place102-checkpoint009", "place"),
                      ("push102-segment003-checkpoint011", "push")):
        v = load[s]
        add(s, "seed-102", None, phrase, "success", v["qualification_sha256"], v.get("contract_samples_sha256"))
    for s in ("batch002-view-grasp-prefix001", "batch003B-cohort001"):
        for w in load[s]["worlds"]:
            for c in w["commands"]:
                add(s, c["world"], c["command"], c["phrase"], c["status"], c.get("qualification_sha256"),
                    None, {"recorded_split": w.get("split"), "rows": c.get("rows")})
    if any("batch007" in json.dumps(r) or r["world"] in {f"seed-{i}" for i in range(120, 124)} for r in rows):
        raise SystemExit("batch007 leaked into union")
    succ = Counter(r["phrase"] for r in rows if r["status"] == "success")
    fail = Counter(r["phrase"] for r in rows if r["status"] != "success")
    mismatch = [r for r in rows if r.get("recorded_split") and r["recorded_split"] != r["split"]]
    out = {"schema": "parent-qualified-four-command-union-v1", "sources": sources,
           "success_counts": dict(succ), "success_total": sum(succ.values()),
           "non_success_counts": dict(fail), "expected": EXPECTED,
           "reproduces_expected": dict(succ) == EXPECTED,
           "split_mismatches": len(mismatch), "excluded": ["batch007 (unqualified, contaminated)"],
           "admitted": False, "rows": rows}
    return out


if __name__ == "__main__":
    out = build()
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("success_counts", "success_total", "non_success_counts",
                                          "reproduces_expected", "split_mismatches")}))
    if not out["reproduces_expected"]:
        sys.exit(2)
