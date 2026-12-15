"""READ-ONLY: B's minimal two-part repro, then per-tick pair (1,2) rows grouped by
leaf pair (witness count, normal, gaps). usage: face_rows.py MINIMAL_JSON START COUNT"""
import json, sys, pathlib
from collections import defaultdict
import legophys as l
m = json.load(open(sys.argv[1])); d = pathlib.Path(m['pile_dir']); pieces = d.parent / 'pieces'
E = sorted(m['entries'], key=lambda e: e['spawn_time_s'])
t = lambda e: (pieces / f"{e['part_id']}.json").read_text()
w = l.World.from_catalog_part(t(E[0]), xyz=E[0]['spawn_xyz_m'], wxyz=E[0]['spawn_wxyz'])
w.step(round((E[1]['spawn_time_s'] - w.time) / w.dt))
w.add_catalog_part(t(E[1]), E[1]['spawn_xyz_m'], E[1]['spawn_wxyz'])
w.step(int(sys.argv[2]))
print('shapes', [ (e['part_id'], [s['kind'] for s in json.loads(t(e))['shapes']][:12]) for e in E])
for _ in range(int(sys.argv[3])):
    w.step(1)
    o = max([-g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0) * 1e3
    g = defaultdict(list)
    for r in w.cached_pile_contact_geometry():
        if r['pair'] == [1, 2]:
            g[tuple(r['subshapes'])].append(r)
    deep = {k: v for k, v in g.items() if min(r['signed_gap_m'] for r in v) < 20e-6}
    print(w.tick, 'ov_mm %.3f' % o, 'vB', [round(x * 1e3, 2) for x in w.velocities()[1][:3]], 'wB', [round(x, 3) for x in w.velocities()[1][3:]],
          {k: (len(v), [round(x, 2) for x in v[0]['normal_body1']], [round(r['signed_gap_m'] * 1e6, 1) for r in v]) for k, v in sorted(deep.items())})
