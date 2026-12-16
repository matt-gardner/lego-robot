"""Final not-settled classification + creep target export.
Inputs: settle/settle-triage.jsonl (+ settle-triage-rerun.jsonl overrides), settle/cold-0612a.jsonl (0.6.12 release
cold, native 10a9917f). Writes settle/report.json and settle/creep-targets.json; copies target states into
settle/states/. MOVE = 0.1 mm (2nd second of 2 s).
Final classes:
  LOST-PART        worst warm mover > 100 mm (part falling off the table; legophys and Rapier agree)
  LATE-SETTLE      warm restore of the end snapshot does not move (generator stopped just before it settled)
  WARM-ONLY        warm moves, cold rebuild of poses+velocities holds (state carried in warm starts/caches)
  PHYSICAL         Rapier moves the SAME body >= MOVE and >= 0.5 x legophys cold (subset hi-res if it ran,
                   else whole-pile default-res); rows without per-body oracle data use the pile max (marked weak)
  ENGINE-CREEP     legophys cold moves, Rapier holds that body
Columns: cold_0611_moves / cold_0612_moves (own-build for v12h-0611 rows is 0.6.11)."""
import json, os, shutil, collections
MOVE = 0.1
rows = {r["attempt"]: r for r in map(json.loads, open("settle/settle-triage.jsonl"))}
if os.path.exists("settle/settle-triage-rerun.jsonl"):
    for r in map(json.loads, open("settle/settle-triage-rerun.jsonl")):
        rows[r["attempt"]] = r
c612 = {}
for r in map(json.loads, open("settle/cold-0612a.jsonl")):
    c612[r["attempt"]] = r["Lc"]
out, targets = [], []
os.makedirs("settle/states", exist_ok=True)
for a, r in sorted(rows.items()):
    own0611 = "v12h-list26-0611" in a
    L11 = r["Lc"] if own0611 else r.get("Lc2")
    L12 = c612.get(a)
    if a not in c612 or r["state"] not in {x for x in [r["state"]]}:
        pass
    weak = False
    if r["Lw"] > 100:
        cl = "LOST-PART"
    elif r["Lw"] < MOVE:
        cl = "LATE-SETTLE"
    elif r["Lc"] < MOVE:
        cl = "WARM-ONLY"
    else:
        o = r.get("RH_on_worst") if r.get("RH") is not None and r.get("Ls", 0) >= MOVE else r.get("RW_on_worst")
        if o is None:
            o = r.get("RH") if r.get("RH") is not None and r.get("Ls", 0) >= MOVE else r.get("RW"); weak = True
        cl = "PHYSICAL" if (o is not None and o >= MOVE and o >= 0.5 * min(r["Lc"], r.get("Ls", r["Lc"]) if r.get("Ls", 0) >= MOVE else r["Lc"])) else "ENGINE-CREEP"
        if o is None:
            cl = "ORACLE-FAILED"
        r["oracle_on_worst"] = o
    row = {"attempt": a.split("lego-canonical/")[1], "class": cl, "oracle_weak": weak, "worst_part": r["worst_name"],
           "worst_body": r["worst"], "bodies": r["bodies"], "Lw_mm": r["Lw"], "Lc_own_mm": r["Lc"], "own_native": r["native"],
           "cold_0611_mm": L11, "cold_0612_mm": L12,
           "cold_0611_moves": None if not isinstance(L11, float) else L11 >= MOVE,
           "cold_0612_moves": None if L12 is None else L12 >= MOVE,
           "Ls_mm": r.get("Ls"), "RH_subset_mm": r.get("RH"), "RW_whole_mm": r.get("RW"),
           "oracle_on_worst_mm": r.get("oracle_on_worst"), "perturbed_moved_of_3": r["Lp_moved_of_3"],
           "chaos_flag": r["chaos_flag"], "state": r["state"]}
    if cl in ("ENGINE-CREEP", "WARM-ONLY") and row["cold_0612_moves"] is not False or (cl == "WARM-ONLY"):
        dst = "settle/states/" + row["attempt"].replace("/", "__") + ".json"
        shutil.copy(r["state"], dst); row["state_durable"] = os.path.abspath(dst)
        if cl == "ENGINE-CREEP" and row["cold_0612_moves"]:
            targets.append(row)
    out.append(row)
cnt = collections.Counter(r["class"] for r in out)
by = collections.Counter((r["class"], r["cold_0612_moves"]) for r in out)
json.dump({"counts": cnt, "class_x_moves_on_0612_cold": {f"{k[0]}|0612moves={k[1]}": v for k, v in by.items()},
           "rows": out}, open("settle/report.json", "w"), indent=1)
json.dump({"note": "ENGINE-CREEP not-settled failures (legophys cold moves >= 0.1 mm in the 2nd of 2 s, Rapier-Coulomb holds the same body) that STILL move cold-rebuilt on 0.6.12 release (native 10a9917f). Portable states (fasttests-pile-state-v1).",
           "targets": targets}, open("settle/creep-targets.json", "w"), indent=1)
print(json.dumps({"counts": cnt, "x0612": {f"{k[0]}|{k[1]}": v for k, v in by.items()}, "targets": len(targets)}, indent=1))
