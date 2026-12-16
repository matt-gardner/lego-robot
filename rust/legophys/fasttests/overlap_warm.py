"""Warm continuation of an overlap-at-rest attempt: restore world.snapshot, report the table/body depth over 2 s.
usage: python overlap_warm.py SNAPSHOT_DIR BODY_ID"""
import hashlib, json, os, sys
import legophys
d, bid = sys.argv[1], int(sys.argv[2])
w = legophys.World.restore(open(os.path.join(d, "world.snapshot"), "rb").read())
def depth():
    c = [t for t in w.current_contacts() if bid in (t[0], t[1]) and 0 in (t[0], t[1])]
    return round(-min(t[2] for t in c) * 1e3, 4) if c else None
out = {"native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "depth_mm": []}
for k in range(5):
    w.step(1 if k == 0 else 250); out["depth_mm"].append(depth())
print(json.dumps(out))
