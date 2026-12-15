"""READ-ONLY creep probe (same-build snapshot). Steps 1 s, finds the body with the
largest net displacement, then for its rows over 5 ticks prints the friction
utilisation |t|/(mu*n), normal load, gap and witness position (churn).
usage: creep_probe.py PILE_DIR"""
import json, math, sys, hashlib
from collections import defaultdict
from pathlib import Path
import legophys as l
d = Path(sys.argv[1]); pile = json.loads((d / 'pile.json').read_text())
assert pile['engine']['native_sha256'] == hashlib.sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest(), 'other build'
first = (d.parent / 'pieces' / f"{pile['plan'][0]['part_id']}.json").read_text()
w = l.World.from_catalog_part(first, xyz=[0, 0, 0.1], wxyz=[1, 0, 0, 0]); w.reset((d / 'world.snapshot').read_bytes())
p0 = [p[:3] for p in w.poses()]
w.step(500)
disp = sorted(((math.dist(p[:3], q) * 1e6, i + 1) for i, (p, q) in enumerate(zip(w.poses(), p0))), reverse=True)
print('top net displacement um/1s:', [(round(a, 1), b, pile['plan'][b - 1]['part_id']) for a, b in disp[:5]])
mu = {r['id']: r.get('friction', 0.5) for r in []}
b = disp[0][1]
print('body', b, 'v', [round(x * 1e3, 3) for x in w.velocities()[b - 1]])
for k in range(5):
    w.step(1)
    rows = [r for r in w.cached_pile_contact_geometry() if b in r['pair'] and r['solver_eligible']]
    out = []
    for r in rows:
        n = r['normal_body1']; J = r['solver_impulse_world_ns']
        # normal in world: approximate with body-1 normal when body 1 is the table; report raw components otherwise
        jn = abs(J[0] * n[0] + J[1] * n[1] + J[2] * n[2]) if r['pair'][0] == 0 else math.hypot(*J)
        jt = math.sqrt(max(0., sum(x * x for x in J) - jn * jn))
        out.append((tuple(r['pair']), tuple(r['subshapes']), round(r['signed_gap_m'] * 1e6, 1), '%.2e' % jn, round(jt / (0.5 * jn), 2) if jn > 0 else None,
                    [round(x * 1e3, 2) for x in r['point_body1_m']]))
    print(w.tick, 'rows', len(rows), sorted(out)[:10])
