#!/bin/bash
# Per-batch HEADLINE triage over ALL rejected seeds (coordinator): generator failures (failed_attempt_*) plus
# gate-rejected generator passes (ejection gate, hard-motion gate, post-accept stability gate = piles present in
# seed_*/pile_0001 but absent from the final accepted.json). Scoring (Matt's rule): ENGINE = fails where the
# reference (Rapier-Coulomb / analytic) holds; PHYSICAL; WARM-ONLY (not reproducible cold).
# usage: triage_headline.sh BATCH_DIR PYTHON TAG
set -u
B=$1; PY=$2; TAG=$3
HERE=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
OUT=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage/headline-$(basename $(dirname $B))-$(basename $B)
mkdir -p $OUT
cd $HERE
# 1. generator failures: cold rebuild of the end state + Rapier
$PY rejudge.py export $B $TAG $OUT > $OUT/export.log 2>&1
# 1b. engine blow-ups (coordinator: s1264): any exported state with a body below z = -1 m is counted ENGINE (BLOWUP)
# without a cold rebuild / Rapier run (they can take hours); moved to states_blowup/, listed in blowups.json.
$PY - "$OUT" <<'EOF'
import json, os, sys, glob, shutil
OUT = sys.argv[1]; os.makedirs(os.path.join(OUT, "states_blowup"), exist_ok=True); rows = []
for f in sorted(glob.glob(os.path.join(OUT, "states", "*.json"))):
    zs = [b["pose_xyz_wxyz"][2] for b in json.load(open(f))["bodies"]]
    if min(zs) < -1.0:
        rows.append({"state": os.path.basename(f), "bodies_below_-1m": sum(z < -1.0 for z in zs), "min_z_m": min(zs)})
        shutil.move(f, os.path.join(OUT, "states_blowup", os.path.basename(f)))
json.dump(rows, open(os.path.join(OUT, "blowups.json"), "w"), indent=1)
EOF
$PY rejudge.py eval $OUT $TAG > $OUT/eval.log 2>&1
$PY rejudge.py oracle $OUT > $OUT/oracle.log 2>&1
$PY rejudge.py report $OUT > $OUT/report.txt 2>&1
# 2. gate rejects (generator-passed piles not in the final accepted.json)
$PY - "$B" "$OUT" > $OUT/gates.txt 2>&1 <<'EOF'
import json, os, subprocess, sys, glob
B, OUT = sys.argv[1], sys.argv[2]
acc = {a["pile"] for a in json.load(open(os.path.join(B, "accepted.json")))["accepted"]}
piles = sorted(os.path.relpath(p, B) for p in glob.glob(os.path.join(B, "seed_*", "pile_*")) if os.path.isdir(p))
rej = [p for p in piles if p not in acc]
rows = []
for p in rej:
    d = os.path.join(B, p)
    gate = "stability"
    try:
        if json.load(open(os.path.join(d, "gate-ejection.json"))).get("ejected"):
            gate = "ejection"
    except Exception:
        pass
    try:
        if json.load(open(os.path.join(d, "gate-hard-motion.json"))).get("hard"):
            gate = "hard_motion"
    except Exception:
        pass
    if gate == "ejection":
        r = subprocess.run([sys.executable, "eject_headline.py", d], capture_output=True, text=True)
        try:
            row = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            row = {"pile": p, "label": "ERROR", "err": r.stderr[-300:]}
    else:
        r = subprocess.run([sys.executable, "stability_headline.py", d], capture_output=True, text=True)
        try:
            row = json.loads(r.stdout.strip().splitlines()[-1])
            row["label"] = {"PHYSICAL_WARM": "PHYSICAL"}.get(row["label"], row["label"])
        except Exception:
            row = {"pile": p, "label": "ERROR", "err": r.stderr[-300:]}
    row["gate"] = gate
    rows.append(row); print(json.dumps(row), flush=True)
pend = []
if pend:
    sys.path.insert(0, os.getcwd())
    import rejudge
    G = os.path.join(OUT, "gates")
    rejudge.export(B, "gate", G, piles=[r["pile"] for r in pend])
    rejudge.evaluate(G, "gate")
    rejudge.oracle(G)
    ev = {json.loads(l)["state"]: json.loads(l) for l in open(os.path.join(G, "eval_gate.jsonl"))}
    orc = {json.loads(l)["state"]: json.loads(l) for l in open(os.path.join(G, rejudge.ORACLE_FILE))}
    for r in pend:
        s = "gate__" + r["pile"].split("/")[0] + ".json"
        e, o = ev.get(s), orc.get(s, {})
        if e is None:
            r["label"] = "ERROR"; continue
        r.update(worst_mm=e["worst_mm"], worst_name=e["worst_name"], overlap_mm=e["overlap_mm"])
        if not e["fails"]:
            r["label"] = "WARM_ONLY"
        elif "rapier_mv" not in o:
            r["label"] = "NO_REF"
        else:
            rm = o["rapier_mv"][e["worst_body"] - 1]; r["rapier_mm"] = rm
            r["label"] = "ENGINE" if (e["overlap_mm"] > 1.0 or rm < max(0.1, 0.5 * e["worst_mm"])) else "PHYSICAL"
        print(json.dumps(r), flush=True)
json.dump(rows, open(os.path.join(OUT, "gate_rejects.json"), "w"), indent=1)
EOF
# 3. combined HEADLINE
$PY - "$B" "$OUT" > $OUT/HEADLINE.txt <<'EOF'
import json, os, sys, glob, collections
B, OUT = sys.argv[1], sys.argv[2]
n = sum(1 for f in glob.glob(os.path.join(B, "seed_*", "attempts.jsonl")) for _ in open(f))
acc = len(json.load(open(os.path.join(B, "accepted.json")))["accepted"])
hl = json.load(open(os.path.join(OUT, "headline.json"))) if os.path.exists(os.path.join(OUT, "headline.json")) else {}
gen = next(iter(hl.values()), {"ENGINE": 0, "PHYSICAL": 0, "WARM_ONLY": 0, "NO_REF": 0, "PASS": 0})
gates = json.load(open(os.path.join(OUT, "gate_rejects.json")))
gc = collections.Counter(r["label"].split(" ")[0] for r in gates)
bl = json.load(open(os.path.join(OUT, "blowups.json"))) if os.path.exists(os.path.join(OUT, "blowups.json")) else []
eng = gen["ENGINE"] + gc["ENGINE"] + len(bl); phy = gen["PHYSICAL"] + gc["PHYSICAL"]; warm = gen["WARM_ONLY"] + gen.get("PASS", 0) + gc["WARM_ONLY"]
rejected = n - acc
print(f"batch {B}: {n} attempts, {acc} accepted (final 4-gate list), {rejected} rejected "
      f"({len(glob.glob(os.path.join(OUT, 'states', '*.json'))) + len(bl)} generator failures, {len(gates)} gate rejects)")
print(f"HEADLINE  ENGINE {eng}/{n} ({100 * eng / max(1, n):.1f}%)   PHYSICAL {phy}   WARM-ONLY/chaos {warm}   "
      f"pending {gc['PENDING']}   error {gc['ERROR']}")
print("generator failures:", gen, "+ ENGINE(BLOWUP)", len(bl))
for r in bl:
    print(" blowup ENGINE", r)
for r in gates:
    print(" gate", r.get("gate"), r.get("pile"), r.get("label"), {k: r[k] for k in ("part", "legophys_peak_hspeed", "rapier_coulomb_peak_hspeed", "warm_worst", "warm_max_net_mm", "rapier_net_on_warm_worst_mm", "cold_max_net_mm", "rapier_net_on_cold_worst_mm") if k in r})
EOF
cat $OUT/HEADLINE.txt
