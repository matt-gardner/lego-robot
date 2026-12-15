"""Reconcile pile renders against each run's authoritative accepted.json."""
import json, sys
from pathlib import Path
DATA = Path("/Library/MgardnerWeb/private/data/lego-robot-data")
for run in sorted((DATA / "lego-canonical").glob("piles-rust-v*")):
    only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--run=")]
    if only and run.name not in only:
        continue
    acc_path = run / "accepted.json"
    m = run.name.split("-")[2] if run.name.count("-") >= 2 else ""
    out = DATA / "outputs" / f"piles-rust-{m}-videos"
    if not acc_path.exists() or not (out / "locators.json").exists():
        continue
    acc = json.loads(acc_path.read_text())
    accepted = {a["pile"].replace("/", "_") for a in acc["accepted"]}
    rejected = {a["pile"].replace("/", "_"): a for a in acc.get("rejected_ejection", [])}
    loc = json.loads((out / "locators.json").read_text())
    done = {v["pile_id"] for v in loc["videos"]}
    changed = False
    for v in loc["videos"]:
        pid = v["pile_id"]
        if "failed_attempt" in pid or v.get("withdrawn"):
            continue
        if pid not in accepted:
            r = rejected.get(pid)
            v["withdrawn"] = True
            v["withdrawn_reason"] = (f"not in {acc_path.name} 'accepted'" + (
                f"; rejected_ejection: part {r['part_hspeed']} at {r['hspeed']:.2f} m/s, travel {r['travel']*1e3:.0f} mm"
                if r else ""))
            prev = v.get("visual_review", "")
            v["visual_review"] = ({**prev, "withdrawn": True} if isinstance(prev, dict)
                                  else "WITHDRAWN - not for Review. " + prev)
            print("WITHDRAW", run.name, pid); changed = True
    if changed and "--apply" in sys.argv:
        (out / "locators.json").write_text(json.dumps(loc, indent=1))
    todo = sorted(a for a in accepted if a not in done)
    print("TODO", run.name, " ".join(str(run / t.replace("_pile", "/pile", 1)) for t in todo))
