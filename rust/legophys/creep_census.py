"""READ-ONLY census of unsettled piles (same-build snapshots): after 1 s, the 3
bodies with largest net displacement, their |v| (mm/s), |w| (rad/s) and shape kinds.
usage: creep_census.py RUN_DIR"""
import json, math, sys, hashlib, collections
from pathlib import Path
import legophys as l
so = hashlib.sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest()
for att in sorted(Path(sys.argv[1]).glob('seed*/failed_attempt_*')):
    pile = json.loads((att / 'pile.json').read_text())
    if pile['checks'].get('settled') is not False or pile['engine']['native_sha256'] != so:
        continue
    pieces = att.parent / 'pieces'
    w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
    w.reset((att / 'world.snapshot').read_bytes())
    p0 = [p[:3] for p in w.poses()]; w.step(500)
    disp = sorted(((math.dist(p[:3], q) * 1e6, i + 1) for i, (p, q) in enumerate(zip(w.poses(), p0))), reverse=True)[:3]
    out = []
    for dum, b in disp:
        v = w.velocities()[b - 1]; pid = pile['plan'][b - 1]['part_id']
        kinds = collections.Counter(s['kind'] for s in json.loads((pieces / f'{pid}.json').read_text())['shapes'])
        out.append((pid, round(dum, 1), round(math.hypot(*v[:3]) * 1e3, 3), round(math.hypot(*v[3:]), 3), dict(kinds)))
    print(att.parent.name, out, flush=True)
