"""Independently verify published Rust catalog piles: hashes, restore, and rest."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import legophys
import legophys._native

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
native = hashlib.sha256(Path(legophys._native.__file__).read_bytes()).hexdigest()
assert native == manifest["engine"]["native_sha256"], "engine binary differs from builder"
for pid, row in manifest["parts"].items():
    assert hashlib.sha256((root / "pieces" / f"{pid}.json").read_bytes()).hexdigest() == row["sha256"]
bad = []
piles = sorted(root.glob("pile_*"))
for d in piles:
    pile = json.loads((d / "pile.json").read_text())
    snap = (d / "world.snapshot").read_bytes()
    ok = hashlib.sha256(snap).hexdigest() == pile["snapshot_sha256"]
    w = legophys.World.restore(snap)
    p0 = np.asarray(w.poses())
    ok &= np.allclose(p0, pile["final_poses_xyzwxyz"], atol=0, rtol=0)
    w.step(1000)  # 2 more seconds of native dynamics
    drift = float(np.abs(np.asarray(w.poses())[:, :3] - p0[:, :3]).max())
    ok &= drift < 1e-3
    print(d.name, len(pile["plan"]), "parts drift_m=%.2e" % drift, "OK" if ok else "FAIL")
    if not ok:
        bad.append(d.name)
print(json.dumps({"piles": len(piles), "failed": bad, "engine": legophys.__version__, "native_sha256": native}))
sys.exit(1 if bad else 0)
