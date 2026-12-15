"""Post-accept stability gate (coordinator decision): restore each accepted pile's end world.snapshot on
the SAME build, continue 5 s, reject if any body's net displacement > 1 mm. Every pile records max net and
path; piles with max net > 0.1 mm are flagged "not fully at rest" (not rejected).
Run AFTER ejection_gate.py. Writes per-pile gate-post-accept.json (reused if present for the same native),
keeps the pre-gate list once as accepted-pre-stability.json, and rewrites accepted.json.
usage: post_accept_gate.py RUN_DIR"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native

SECONDS, REJECT_M, FLAG_M = 5., 1e-3, 1e-4
run = Path(sys.argv[1])
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()
A = json.loads((run / "accepted.json").read_text())
gate_name = f"post_accept_gate.py: {SECONDS:g} s continuation from end snapshot, reject max net > 1 mm, flag > 0.1 mm"
if gate_name in A.get("gates", []):
    sys.exit("accepted.json already has the post-accept gate")
pre = run / "accepted-pre-stability.json"
if not pre.exists():
    pre.write_text(json.dumps(A, indent=1))


def measure(d):
    p = json.loads((d / "pile.json").read_text())
    if p["engine"]["native_sha256"] != native:
        raise SystemExit(f"{d}: written by {p['engine']['native_sha256'][:12]}, running {native[:12]} (same build required)")
    g = d / "gate-post-accept.json"
    if g.exists():
        r = json.loads(g.read_text())
        if r.get("native_sha256") == native and r.get("seconds") == SECONDS:
            return r
    w = legophys.World.restore((d / "world.snapshot").read_bytes())
    x0 = np.asarray(w.poses())[:, :3]; prev = x0; path = np.zeros(len(x0))
    for _ in range(round(SECONDS / w.dt / 10)):
        w.step(10)
        x = np.asarray(w.poses())[:, :3]; path += np.linalg.norm(x - prev, axis=1); prev = x
    net = np.linalg.norm(prev - x0, axis=1)
    i = int(net.argmax())
    r = {"native_sha256": native, "seconds": SECONDS, "max_net_mm": float(net[i] * 1e3), "max_path_mm": float(path.max() * 1e3),
         "worst_part": p["plan"][i]["part_id"], "worst_index": i,
         "n_bodies_net_gt_0p1mm": int((net > FLAG_M).sum()), "n_bodies_net_gt_1mm": int((net > REJECT_M).sum()),
         "movers_gt_0p1mm": [[p["plan"][j]["part_id"], round(float(net[j] * 1e3), 3)] for j in np.argsort(-net) if net[j] > FLAG_M][:20]}
    r["rejected"] = r["max_net_mm"] > REJECT_M * 1e3
    r["not_fully_at_rest"] = r["max_net_mm"] > FLAG_M * 1e3
    g.write_text(json.dumps(r, indent=1))
    return r


keep, rej = [], []
for e in A["accepted"]:
    r = measure(run / e["pile"])
    e = dict(e, post_accept_max_net_mm=r["max_net_mm"], post_accept_max_path_mm=r["max_path_mm"],
             post_accept_worst_part=r["worst_part"], not_fully_at_rest=r["not_fully_at_rest"])
    (rej if r["rejected"] else keep).append(e)
    print(json.dumps({"pile": e["pile"], "max_net_mm": round(r["max_net_mm"], 4), "rejected": r["rejected"]}), flush=True)
A.update(accepted=keep, rejected_post_accept=rej, gates=A.get("gates", []) + [gate_name],
         post_accept_native_sha256=native)
(run / "accepted.json").write_text(json.dumps(A, indent=1))
print(json.dumps({"accepted": len(keep), "rejected_post_accept": [e["pile"] for e in rej],
                  "not_fully_at_rest": sum(e["not_fully_at_rest"] for e in keep)}))
