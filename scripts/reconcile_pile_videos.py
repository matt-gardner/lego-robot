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


def _reject_detail(found) -> str:
    """Human-readable cause from any rejected_* list in accepted.json."""
    if not found:
        return ""
    name, r = found
    if name == "rejected_ejection":
        return (f"; {name}: part {r['part_hspeed']} at {r['hspeed']:.2f} m/s, "
                f"travel {r['travel'] * 1e3:.0f} mm")
    if name == "rejected_post_accept":
        return (f"; {name}: part {r.get('post_accept_worst_part')} moved "
                f"{r.get('post_accept_max_net_mm', float('nan')):.2f} mm net after acceptance")
    extras = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in r.items() if k != "pile" and isinstance(v, (int, float, str)))[:200]
    return f"; {name}: {extras}"


def reconcile(data: Path, only=(), apply=False, force=False) -> dict:
    """Return {run_name: {"todo": [pile dirs], "withdraw": [pile ids], "skipped": reason|None}}."""
    report = {}
    runs = sorted((data / "lego-canonical").glob("piles-rust-v*")) + sorted(
        p for p in (data / "outputs").glob("pile-triage-*") if p.is_dir() and not p.name.endswith("-videos"))
    units = []                                   # (report name, dir holding accepted.json, top run dir, batch?)
    for run in runs:
        if (run / "accepted.json").exists():
            units.append((run.name, run, run, False))
        else:                                    # batched layout: run/batch_*/accepted.json, each batch a unit
            units += [(f"{run.name}/{b.name}", b, run, True)
                      for b in sorted(run.glob("batch_*")) if (b / "accepted.json").exists()]
    for name_, acc_dir, run, batch in units:
        if only and name_ not in only and run.name not in only:
            continue
        parts = run.name.split("-")
        out = (data / "outputs" / f"piles-rust-{parts[2] if len(parts) > 2 else ''}-videos"
               if run.name.startswith("piles-rust-") else data / "outputs" / f"{run.name}-videos")
        acc_path = acc_dir / "accepted.json"
        acc = json.loads(acc_path.read_text())
        accepted = {_key(a["pile"]) for a in acc["accepted"]}
        rejected = {_key(a["pile"]): (name, a) for name, rows in acc.items()
                    if name.startswith("rejected_") and isinstance(rows, list) for a in rows}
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
                if "failed_attempt" in pid or pid in accepted:
                    continue
                if batch and not str(v.get("seed_dir", "")).startswith(str(acc_dir) + "/"):
                    continue                     # another batch's video: judged by that batch's accepted.json
                reason = f"not in {acc_path.name} 'accepted'" + _reject_detail(rejected.get(pid))
                if v.get("withdrawn"):
                    if v.get("withdrawn_reason") != reason and pid in rejected:   # a gate now names the cause
                        v["withdrawn_reason"] = reason
                        entry["withdraw"].append(pid)
                    continue
                _withdraw(v, reason)
                entry["withdraw"].append(pid)
            if entry["withdraw"] and apply:
                (out / "locators.json").write_text(json.dumps(loc, indent=1))
        entry["todo"] = [str(acc_dir / k.replace("_pile", "/pile", 1)) if k.startswith("seed_") else str(acc_dir / k)
                         for k in sorted(accepted - done)]
        report[name_] = entry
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
