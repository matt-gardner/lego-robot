"""READ-ONLY jump finder: same-build snapshot; per tick, position change of BODY
vs v*dt (velocity-explained motion). Prints ticks where the unexplained jump
exceeds 2 um, with the body's rows at that tick.
usage: jump_probe.py PILE_DIR BODY TICKS"""
import json, math, sys, hashlib
from pathlib import Path
import legophys as l
d = Path(sys.argv[1]); b = int(sys.argv[2]); pile = json.loads((d / 'pile.json').read_text())
assert pile['engine']['native_sha256'] == hashlib.sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest()
w = l.World.from_catalog_part((d.parent / 'pieces' / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset((d / 'world.snapshot').read_bytes())
prev = w.poses()[b - 1][:3]
for _ in range(int(sys.argv[3])):
    w.step(1)
    p = w.poses()[b - 1][:3]; v = w.velocities()[b - 1][:3]
    jump = [(p[i] - prev[i] - v[i] * w.dt) * 1e6 for i in range(3)]
    if math.hypot(*jump) > 2:
        rows = [r for r in w.cached_pile_contact_geometry() if b in r['pair']]
        deep = sorted(rows, key=lambda r: r['signed_gap_m'])[:4]
        print(w.tick, 'jump_um', [round(x, 1) for x in jump], 'v_mm_s', [round(x * 1e3, 3) for x in v],
              [(r['pair'], r['subshapes'], round(r['signed_gap_m'] * 1e6, 1), [round(x, 2) for x in r['normal_body1']]) for r in deep])
    prev = p
