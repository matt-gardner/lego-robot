"""READ-ONLY: per tick, the deepest solver rows of pair (1,2) with their subshapes,
world normals and points, and the body positions (repro-005 case CASE).
usage: rows_repro005.py CASE START COUNT"""
import json, sys
from pathlib import Path
import numpy as np
import legophys as l
rep = json.loads(Path('/mnt/dockyard/lego-robot-data/outputs/pile-f4-static-repro-005/repro.json').read_text())
case = rep['cases'][int(sys.argv[1])]
bodies = sorted(case['bodies'], key=lambda b: b['order'])
texts = [Path(b['manifest']).read_text() for b in bodies]
w = l.World.from_catalog_part(texts[0], xyz=bodies[0]['xyz'], wxyz=bodies[0]['wxyz'])
w.add_catalog_part(texts[1], bodies[1]['xyz'], bodies[1]['wxyz'])
def rot(q):
    a, b, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])
w.step(int(sys.argv[2]))
for _ in range(int(sys.argv[3])):
    w.step(1)
    P = w.poses()
    rows = [r for r in w.cached_pile_contact_geometry() if sorted(r['pair']) == [1, 2]]
    rows.sort(key=lambda r: r['signed_gap_m'])
    print(w.tick, 'pos_mm', [[round(x * 1e3, 4) for x in p[:3]] for p in P])
    for r in rows[:4]:
        a = r['pair'][0]
        R = rot(P[a - 1][3:]) if a > 0 else np.eye(3)
        n = R @ np.array(r['normal_body1'])
        print('   pair', r['pair'], 'sub', r['subshapes'], 'gap_mm %.4f' % (r['signed_gap_m'] * 1e3), 'n_world', np.round(n, 3),
              'elig', r['solver_eligible'], 'Pn %.3e' % float(np.dot(n, r['solver_impulse_world_ns'])))
