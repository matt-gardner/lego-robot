"""Summarise triage jsonl into TRIAGE.md + triage_cases.json (top cases per class as runnable scenes).
Reclassification: Rapier with 1 substep is unstable on whole piles (pile-median motion of several mm), so
R1/RI cannot separate SUBSTEP from FRICTION; every case where legophys moves and Rapier (8 substeps) holds is
reported as SOLVER (sub-labelled by the RC column: FRICTION if Coulomb Rapier also moves)."""
import json, os, sys, shutil, collections
src, out_md = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(src)]
for r in rows:
    L = r.get("L_eff", r["L"])
    if r["class"] in ("SQUEEZE", "NOREPRO", "PHYSICAL", "ERROR"):
        r["final"] = r["class"]
    else:
        r["final"] = "SOLVER/FRICTION" if r["RC"] >= max(0.1, 0.5 * L) else "SOLVER"
c = collections.Counter(r["final"] for r in rows)
lines = ["# Root-cause triage (v11, 0.6.7 native 3f3901f3)", "",
         "Whole pile rebuilt cold from the end poses, plus a warm restore of the pile's own snapshot. Mover motion is measured in the SECOND second (after each engine's transient), on legophys (L = max(cold, warm)) and on Lego-scale Rapier: R = 8 substeps, RC = Coulomb, R1/RI = 1 substep.",
         "R1/RI are uninformative: 1-substep Rapier is unstable on whole piles (pile-median motion several mm).", "",
         "| class | count | meaning |", "|---|---|---|"]
meaning = {"PHYSICAL": "Rapier also moves it about as much: a genuinely unstable configuration",
           "SOLVER": "legophys moves, Rapier (8 substeps) holds: a legophys solver/contact defect (substep vs contact-set needs A's contacts_sbs)",
           "SOLVER/FRICTION": "as SOLVER, and Rapier with Coulomb friction also moves: friction-model sensitive",
           "NOREPRO": "the end state does not move in legophys (the failure happened earlier in generation; needs a mid-settle snapshot)",
           "SQUEEZE": "jam/explosion", "ERROR": "tool error"}
for k, v in c.most_common():
    lines.append(f"| {k} | {v} | {meaning.get(k, '')} |")
lines += ["", "| pile | mover | final class | L cold | L warm | R | RC | R1 | RI |", "|---|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r["final"], -r.get("L_eff", r["L"]))):
    f = lambda k: f"{r[k]:.3f}" if isinstance(r.get(k), float) else "-"
    lines.append(f"| {r['pile']} | {r.get('name')} | {r['final']} | {f('L')} | {f('L_warm')} | {f('R')} | {f('RC')} | {f('R1')} | {f('RI')} |")
open(out_md, "w").write("\n".join(lines) + "\n")
cases = []
for k in ("SOLVER", "SOLVER/FRICTION", "PHYSICAL"):
    top = sorted([r for r in rows if r["final"] == k], key=lambda r: -r.get("L_eff", r["L"]))[:5]
    for r in top:
        st = "triage_" + r["pile"].replace("/", "__") + ".json"
        shutil.copy(os.path.join("/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest/states", st),
                    os.path.join(HERE, "states", st))
        cases.append({"pile": r["pile"], "name": r["name"], "body": r["body"], "class": k.replace("/", "_"),
                      "state": st, "R": r["R"], "L_eff": r.get("L_eff", r["L"])})
json.dump(cases, open(os.path.join(HERE, "triage_cases.json"), "w"), indent=1)
print(dict(c), len(cases), "scenes")
