"""Contact-set side-by-side for a harvested scene's target at tick 1: legophys rows
(cached_pile_contact_geometry) vs Rapier manifold points (oracle dump).
usage: contacts_sbs.py SEED_TAG TARGET"""
import sys, json, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np, subprocess
from frozen import load_state, extract
import oracles
tag, tgt = sys.argv[1], int(sys.argv[2])
spec = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if tag in s['state'] and s['target'] == tgt][0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [tgt], frozen=spec['frozen'], dynamic=spec['dynamic'])
i = ids[tgt]
names = {0: 'env'} | {ids[b]: b for b in [tgt] + spec['dynamic']}
w = sc.build(); w.step(1)
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
P = np.asarray(w.poses())
L = {}
for r in w.cached_pile_contact_geometry():
    wi = i + 1
    if wi not in r['pair']: continue
    a, c = r['pair']
    o = c if a == wi else a
    key = 'table' if o == 0 else names.get(o - 1, o - 1)
    pa = (rot(P[a - 1][3:]) @ np.array(r['point_body1_m']) + P[a - 1][:3]) if a else np.array(r['point_body1_m'])
    n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
    L.setdefault(key, []).append((round(r['signed_gap_m'] * 1e6, 1), r['solver_eligible'], np.round(pa * 1e3, 2).tolist(), np.round(n, 3).tolist()))
print('LEGOPHYS rows of target', tgt)
for k, v in L.items():
    print(' ', k, len(v), 'touching', sum(1 for x in v if x[0] < 0.5), sorted(v)[:8])
bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": j == 0} for j, (m, x, q) in enumerate(sc.items)]
import oracle_geom
for bb in bodies:
    bb["manifest"]["shapes"], _ = oracle_geom.convert(bb["manifest"]["shapes"])
spec2 = {"dt": 0.002, "steps": 1, "record_every": 1, "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0},
         "bodies": bodies, "dump_body": i, "dump_ticks": 1, "tube_segments": int(os.environ.get('TUBE_SEGMENTS', '24'))}
out = subprocess.run([oracles.rapier_binary()], input=json.dumps(spec2), capture_output=True, text=True, check=True)
for line in out.stderr.splitlines():
    if not line.startswith('{'): continue
    rows = json.loads(line)['rows']; by = {}
    for r in rows:
        k = 'table' if r['other'] == -1 else names.get(r['other'], r['other'])
        by.setdefault(k, []).append((round(r['dist'] * 1e6, 1), np.round(np.array(r['point']) * 1e3, 2).tolist(), np.round(r['normal'], 3).tolist(), r['n_solver'], 'sub', r.get('sub_self'), r.get('sub_other')))
    print('RAPIER points of target', tgt)
    for k, v in by.items():
        print(' ', k, len(v), 'touching', sum(1 for x in v if x[0] < 0.5), sorted(v)[:8])
