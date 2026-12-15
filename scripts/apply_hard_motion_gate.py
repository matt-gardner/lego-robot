"""Apply the coordinator's hard-motion gate (A's hard_motion.py, unchanged) to a run and
REMOVE failures from the accepted set: pile_* -> failed_attempt_*_hardmotion, with
pile.json acceptance FAILED and attempts.jsonl row passed=false + reason. Idempotent.
usage: apply_hard_motion_gate.py RUN_DIR (containing seed_*/)"""
import importlib.util
import json
import sys
from pathlib import Path

HM = "/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.6-release/hard_motion.py"
spec = importlib.util.spec_from_file_location("hard_motion", HM)
hm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hm)

run = Path(sys.argv[1])
summary = []
for sd in sorted(run.glob("seed_*")):
    for d in sorted(sd.glob("pile_*")):
        m = hm.check_attempt(d)
        p = json.loads((d / "pile.json").read_text())
        p.setdefault("checks", {})["no_hard_motion"] = not m["hard"]
        p["hard_motion"] = {**m, "gate": "after last spawn+0.6 s: >1 m/s or >100 rad/s (30 Hz frames + final velocities)",
                            "source": HM}
        if m["hard"]:
            p["passed"] = False
            p["acceptance"] = "FAILED (hard_motion gate; not a pile)"
        (d / "pile.json").write_text(json.dumps(p, indent=1))
        if m["hard"]:
            new = sd / (d.name.replace("pile_", f"failed_attempt_hardmotion_{sd.name}_"))
            d.rename(new)
            rows = [json.loads(l) for l in (sd / "attempts.jsonl").read_text().splitlines()]
            for r in rows:
                if r.get("pile") == d.name:
                    r.update(passed=False, pile=new.name, hard_motion_failed=True,
                             checks={**r.get("checks", {}), "no_hard_motion": False})
            (sd / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary.append({"seed_dir": sd.name, "pile": d.name, "hard": m["hard"], "lin": m["lin"], "ang": m["ang"],
                        "part": m.get("part")})
(run / "hard-motion-gate.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({"checked": len(summary), "removed": sum(s["hard"] for s in summary)}))
