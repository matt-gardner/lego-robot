"""READ-ONLY: same-build snapshot; per-tick velocity of chosen bodies for N ticks
(oscillation vs drift). usage: body_series.py PILE_DIR TICKS BODY..."""
import json, math, sys, hashlib
from pathlib import Path
import legophys as l
d = Path(sys.argv[1]); pile = json.loads((d / 'pile.json').read_text())
assert pile['engine']['native_sha256'] == hashlib.sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest()
first = (d.parent / 'pieces' / f"{pile['plan'][0]['part_id']}.json").read_text()
w = l.World.from_catalog_part(first, xyz=[0, 0, 0.1], wxyz=[1, 0, 0, 0]); w.reset((d / 'world.snapshot').read_bytes())
bodies = [int(x) for x in sys.argv[3:]]; p0 = {b: w.poses()[b - 1][:3] for b in bodies}
for k in range(int(sys.argv[2])):
    w.step(1)
    if k % 10 == 0:
        out = []
        for b in bodies:
            v = w.velocities()[b - 1]; p = w.poses()[b - 1]
            out.append((b, [round(x * 1e3, 2) for x in v[:3]], [round(x, 3) for x in v[3:]], 'disp_um', round(math.dist(p[:3], p0[b]) * 1e6, 1)))
        print(w.tick, out)
