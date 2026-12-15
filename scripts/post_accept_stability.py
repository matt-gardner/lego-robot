"""Post-accept stability probe: continue every ACCEPTED pile for N s from its end world.snapshot on the
SAME build and report per-body net/path displacement. Measurement only; does not change acceptance.
usage: post_accept_stability.py RUN_DIR OUT_JSON [seconds=5]"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native

run, out = Path(sys.argv[1]), Path(sys.argv[2])
secs = float(sys.argv[3]) if len(sys.argv) > 3 else 5.
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()
acc = json.loads((run / "accepted.json").read_text())["accepted"]
rows = []
for e in acc:
    rel = e if isinstance(e, str) else (e.get("pile") or e.get("path") or e.get("dir"))
    d = run / rel
    p = json.loads((d / "pile.json").read_text())
    rec = {"pile": rel}
    if p["engine"]["native_sha256"] != native:
        rec["skipped"] = f"written by {p['engine']['native_sha256'][:12]}, running {native[:12]}"
        rows.append(rec); continue
    w = legophys.World.restore((d / "world.snapshot").read_bytes())
    x0 = np.asarray(w.poses())[:, :3]; prev = x0; path = np.zeros(len(x0))
    for _ in range(round(secs / w.dt / 10)):
        w.step(10)
        x = np.asarray(w.poses())[:, :3]; path += np.linalg.norm(x - prev, axis=1); prev = x
    net = np.linalg.norm(prev - x0, axis=1)
    i = int(net.argmax())
    rec.update(parts=len(x0), max_net_mm=float(net[i] * 1e3), max_path_mm=float(path.max() * 1e3),
               worst_part=p["plan"][i]["part_id"], worst_index=i,
               n_bodies_net_gt_0p1mm=int((net > 1e-4).sum()), n_bodies_net_gt_1mm=int((net > 1e-3).sum()),
               movers_gt_0p1mm=[[p["plan"][j]["part_id"], round(float(net[j] * 1e3), 3)] for j in np.argsort(-net) if net[j] > 1e-4][:10])
    rows.append(rec)
    print(json.dumps({k: rec[k] for k in ("pile", "max_net_mm", "worst_part", "n_bodies_net_gt_0p1mm")}), flush=True)
ok = [r for r in rows if "skipped" not in r]
summary = {"run": str(run), "native": native, "seconds": secs, "accepted": len(acc), "measured": len(ok),
           "piles_net_gt_0p1mm": sum(r["max_net_mm"] > .1 for r in ok), "piles_net_gt_1mm": sum(r["max_net_mm"] > 1 for r in ok),
           "rows": rows}
out.write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("accepted", "measured", "piles_net_gt_0p1mm", "piles_net_gt_1mm")}))
