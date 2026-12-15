"""Reconcile pile settling-video renders against each run's authoritative accepted.json.

Dry run by default: prints TODO (accepted piles not yet rendered) and WITHDRAW
(rendered piles no longer accepted). --apply writes withdrawals to locators.json.
An empty "accepted" list never withdraws anything unless --force: that has meant a
gate that scanned nothing (e.g. a run whose layout the gate did not understand).
"""
import argparse
import json
from pathlib import Path

DATA = Path("/Library/MgardnerWeb/private/data/lego-robot-data")


def _key(pile: str) -> str:
    return pile.replace("/", "_")


def _withdraw(video: dict, reason: str) -> None:
    video["withdrawn"] = True
    video["withdrawn_reason"] = reason
    prev = video.get("visual_review", "")
    video["visual_review"] = ({**prev, "withdrawn": True} if isinstance(prev, dict)
                              else "WITHDRAWN - not for Review. " + prev)


def reconcile(data: Path, only=(), apply=False, force=False) -> dict:
    """Return {run_name: {"todo": [pile dirs], "withdraw": [pile ids], "skipped": reason|None}}."""
    report = {}
    for run in sorted((data / "lego-canonical").glob("piles-rust-v*")):
        if only and run.name not in only:
            continue
        parts = run.name.split("-")
        out = data / "outputs" / f"piles-rust-{parts[2] if len(parts) > 2 else ''}-videos"
        acc_path = run / "accepted.json"
        if not acc_path.exists():
            continue
        acc = json.loads(acc_path.read_text())
        accepted = {_key(a["pile"]) for a in acc["accepted"]}
        rejected = {_key(a["pile"]): a for a in acc.get("rejected_ejection", [])}
        loc_path = out / "locators.json"
        # A new run has no output folder yet: everything accepted is TODO.
        loc = json.loads(loc_path.read_text()) if loc_path.exists() else {"videos": []}
        done = {v["pile_id"] for v in loc["videos"]}
        entry = {"todo": [], "withdraw": [], "skipped": None}
        if not accepted and not force:
            entry["skipped"] = "accepted list is empty; refusing to withdraw (use force)"
        else:
            for v in loc["videos"]:
                pid = v["pile_id"]
                if "failed_attempt" in pid or v.get("withdrawn") or pid in accepted:
                    continue
                r = rejected.get(pid)
                _withdraw(v, f"not in {acc_path.name} 'accepted'" + (
                    f"; rejected_ejection: part {r['part_hspeed']} at {r['hspeed']:.2f} m/s, "
                    f"travel {r['travel'] * 1e3:.0f} mm" if r else ""))
                entry["withdraw"].append(pid)
            if entry["withdraw"] and apply:
                (out / "locators.json").write_text(json.dumps(loc, indent=1))
        entry["todo"] = [str(run / k.replace("_pile", "/pile", 1)) if k.startswith("seed_") else str(run / k)
                         for k in sorted(accepted - done)]
        report[run.name] = entry
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for name, e in reconcile(a.data, a.run, a.apply, a.force).items():
        if e["skipped"]:
            print("SKIP", name, e["skipped"])
        for pid in e["withdraw"]:
            print("WITHDRAW", name, pid)
        print("TODO", name, " ".join(e["todo"]))


if __name__ == "__main__":
    main()
