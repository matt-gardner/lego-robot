"""F4 static repro 005 (data worker): two bodies from pile final states, zero
velocity, 5 s. Reports start/end pair overlap and late-window path (mm/s)."""
import json, pathlib, sys, hashlib
import legophys as l
R = json.loads(pathlib.Path("/mnt/dockyard/lego-robot-data/outputs/pile-f4-static-repro-005/repro.json").read_text())
bad = False
for case in R["cases"]:
    b1, b2 = case["bodies"]
    t = [pathlib.Path(b["manifest"]).read_text() for b in (b1, b2)]
    w = l.World.from_catalog_part(t[0], xyz=b1["xyz"], wxyz=b1["wxyz"])
    w.add_catalog_part(t[1], b2["xyz"], b2["wxyz"])
    ov = lambda: max([-g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0.) * 1e3
    s = ov(); w.step(2000)
    p0 = [p[:3] for p in w.poses()]; w.step(500)
    path = max(sum((x - y) ** 2 for x, y in zip(p[:3], q)) ** .5 for p, q in zip(w.poses(), p0)) * 1e3
    e = ov(); bad |= e > 0.1 or path > 0.1
    print(f"{b1['part_id']}+{b2['part_id']}: overlap {s:.3f} -> {e:.3f} mm; last-1s displacement {path:.4f} mm")
print("RED" if bad else "GREEN"); sys.exit(1 if bad else 0)
