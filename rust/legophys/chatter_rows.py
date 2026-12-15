"""READ-ONLY: load a generator world.snapshot with the SAME build that wrote it,
step 1 s, report the fastest bodies and, for each, its solver rows grouped by
(pair, subshapes): witness count, normals, gaps. usage: chatter_rows.py PILE_DIR"""
import json, math, sys
from collections import defaultdict
from pathlib import Path
import legophys as l
d = Path(sys.argv[1]); pile = json.loads((d / 'pile.json').read_text())
assert pile['engine']['native_sha256'] == __import__('hashlib').sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest(), 'snapshot from another build'
plan = pile['plan']; first = (d.parent / 'pieces' / f"{plan[0]['part_id']}.json").read_text()
w = l.World.from_catalog_part(first, xyz=[0, 0, 0.1], wxyz=[1, 0, 0, 0])
w.reset((d / 'world.snapshot').read_bytes())
peak = defaultdict(float)
for _ in range(100):
    w.step(5)
    for i, v in enumerate(w.velocities()):
        peak[i + 1] = max(peak[i + 1], math.hypot(*v[:3]) * 1e3 + 5 * math.hypot(*v[3:]))
top = sorted(peak.items(), key=lambda kv: -kv[1])[:4]
print('top movers (body, mm/s + 5mm*rad/s):', [(b, round(s, 3)) for b, s in top])
rows = w.cached_pile_contact_geometry()
for b, _ in top:
    groups = defaultdict(list)
    for r in rows:
        if b in r['pair']:
            groups[(tuple(r['pair']), tuple(r['subshapes']))].append(r)
    print('body', b, 'part', plan[b - 1]['part_id'], 'manifold groups', len(groups))
    for k, g in sorted(groups.items())[:12]:
        print('   ', k, 'n_witness', len(g), 'n_body1', [round(x, 3) for x in g[0]['normal_body1']],
              'gaps_um', [round(r['signed_gap_m'] * 1e6, 1) for r in g], 'elig', sum(r['solver_eligible'] for r in g))
