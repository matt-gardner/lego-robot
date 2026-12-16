"""Ejection ensemble report: per case, legophys (k=1/4/8/16 substeps, 8 perturbations, ens/sub*) and the
final K=4 legophys(k=4)+Rapier hi-res pairs (ens/final-*), median and P(>1 m/s).
Verdict on the paired runs: ENGINE-EXCESS if median L > 1.25*median R and P_L(>1) - P_R(>1) >= 0.5;
PHYSICAL if P_R(>1) >= 0.5; else MIXED. usage: ens_report.py > ens/report.json"""
import json, statistics as st, collections, glob
cases = [l.split() for l in open("ens/final-cases.txt")]
F = collections.defaultdict(list)
for f in glob.glob("ens/final-*.jsonl"):
    for r in map(json.loads, open(f)):
        F[r["case"]].append(r)
SUB = collections.defaultdict(dict)
for f in glob.glob("ens/sub*-*.jsonl"):
    k = f.split("/sub")[1].split("-")[0]
    for r in map(json.loads, open(f)):
        SUB[r["case"]].setdefault(k, []).append(r["L"])
rows = []
for src, e, pile in cases:
    key = [c for c in F if c.endswith(pile) and ("0611/" in c) == (e == "0611")]
    if not key:
        rows.append({"build_batch": e, "pile": pile, "verdict": "NO-DATA"}); continue
    rr = F[key[0]]
    L = [r["L"] for r in rr]; R = [r["RH"] for r in rr]
    p = lambda v: sum(x > 1.0 for x in v) / len(v)
    mL, mR, pL, pR = st.median(L), st.median(R), p(L), p(R)
    v = ("ENGINE-EXCESS" if mL > 1.25 * mR and pL - pR >= 0.5 else "PHYSICAL" if pR >= 0.5 else "MIXED")
    sub = {k: {"median": round(st.median(x), 3), "P_gt1": round(p(x), 2), "n": len(x)} for k, x in sorted(SUB.get(key[0], {}).items())}
    rows.append({"build_batch": e, "pile": pile, "early_snapshot": "early" in src, "n": len(rr),
                 "L_median": round(mL, 3), "R_median": round(mR, 3), "L_P_gt1": round(pL, 2), "R_P_gt1": round(pR, 2),
                 "verdict": v, "legophys_substeps": sub})
print(json.dumps({"counts": collections.Counter(r["verdict"] for r in rows),
                  "counts_by_build": {e: collections.Counter(r["verdict"] for r in rows if r["build_batch"] == e) for e in ("069", "0611")},
                  "rows": rows}, indent=1))
