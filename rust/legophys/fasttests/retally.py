"""Re-tally v13 generator failures with the KE-trend rule (coordinator): base class from the cold re-judge
(net + path rule + UNDETERMINED_SPIN), then: if the generator's own warm KE over its last 5 s is RISING or
SUSTAINED and the case comes to rest (worst body's last-1 s path <= 0.1 mm) on 0.6.13 from the same state
(cold-from-snapshot arm), the class is ENGINE (pump; fixed in 0.6.13). Lists seeds per class.
usage: python retally.py"""
import glob, json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rejudge import MOVE, OVL, path_engine, chatter
T = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage"
R = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/reconcile"
ke = {json.loads(l)["attempt"]: json.loads(l) for l in open(f"{R}/ke_all.jsonl")}
c13 = {json.loads(l)["attempt"]: json.loads(l) for l in open(f"{R}/ke51_0613.jsonl")} if os.path.exists(f"{R}/ke51_0613.jsonl") else {}
# zero-plus 7e54e99 = 0.6.13 release physics (bit-identical per perf): use its earlier continuation where present
for l in open(f"{R}/pump_0613.jsonl"):
    r = json.loads(l)
    if r["tag"].startswith("0.6.13") and r["attempt"] not in c13:
        c13[r["attempt"]] = r
TRACED_WARM_ENGINE = {1133: "stale coherence-reused table manifold (A traced; fixed by depth_stale)"}
cls = collections.defaultdict(list); per_batch = collections.defaultdict(collections.Counter)
for D in sorted(glob.glob(f"{T}/headline-piles-rust-v13-0612-list26-batch_*")):
    batch = D.split("-")[-1] if False else D.rsplit("batch_", 1)[1]
    ev = {json.loads(l)["state"]: json.loads(l) for l in open(f"{D}/eval_v13.jsonl")}
    OF = next((f"{D}/{n}" for n in ("oracle_pgs32_ale0.01.jsonl", "oracle_pgs32.jsonl") if os.path.exists(f"{D}/{n}")), f"{D}/oracle.jsonl")
    orc = {json.loads(l)["state"]: json.loads(l) for l in open(OF)} if os.path.exists(OF) else {}
    for s, e in ev.items():
        seed = int(s.split("seed_")[1].split(".")[0]); att = f"failed_attempt_s{seed}_0001"
        o = orc.get(s, {}); mv = o.get("rapier_mv")
        if not e.get("fails"):
            c = "WARM_ONLY"
        elif mv is None:
            c = "NO_REF"
        elif e["overlap_mm"] > OVL or mv[e["worst_body"] - 1] < max(MOVE, 0.5 * e["worst_mm"]):
            c = "ENGINE"
        elif path_engine(e, o):
            c = "ENGINE_PATH"
        elif chatter(e):
            c = "UNDETERMINED_SPIN"
        else:
            c = "PHYSICAL"
        k = ke.get(att, {}); r13 = c13.get(att)
        if k.get("trend") in ("RISING", "SUSTAINED") and r13 is not None and \
                r13["cold_from_snapshot"]["last1s_path_mm"] <= 0.1 and not c.startswith("ENGINE"):
            c = f"ENGINE_PUMP(was {c})"
        elif k.get("trend") in ("RISING", "SUSTAINED") and r13 is None and not c.startswith("ENGINE"):
            c = f"PENDING_0613({c})"
        if seed in TRACED_WARM_ENGINE and c == "WARM_ONLY":
            c = "WARM_ENGINE(traced)"
        cls[c].append(seed); per_batch[batch][c.split("(")[0]] += 1
for b, cnt in sorted(per_batch.items(), key=lambda x: int(x[0].split("-")[0])):
    print(b, dict(cnt))
print("--- totals")
tot = collections.Counter()
for c, s in cls.items():
    tot[c.split("(")[0]] += len(s)
print(dict(tot))
for c, s in sorted(cls.items()):
    print(f"{c:40s} {len(s):3d}  {sorted(s)}")
