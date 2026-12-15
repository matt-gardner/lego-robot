"""Contact-set side-by-side on a whole-pile state (all bodies, cold from poses):
legophys rows of body index K (poses order) vs Rapier points (fixed=() like the scene).
usage: contacts_full.py STATE_JSON K [tube_segments]"""
import sys, json, os, subprocess
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
import oracles
st = load_state(sys.argv[1]); K = int(sys.argv[2]); segs = int(sys.argv[3]) if len(sys.argv) > 3 else 24
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build(); w.step(1)
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
P = np.asarray(w.poses()); wi = K + 1
L = {}
for r in w.cached_pile_contact_geometry():
    if wi not in r['pair']: continue
    a, c = r['pair']; o = c if a == wi else a
    key = 'table' if o == 0 else o - 1
    pa = (rot(P[a - 1][3:]) @ np.array(r['point_body1_m']) + P[a - 1][:3]) if a else np.array(r['point_body1_m'])
    n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
    L.setdefault(key, []).append((round(r['signed_gap_m'] * 1e6, 1), r['solver_eligible'], r['subshapes'], np.round(pa * 1e3, 2).tolist(), np.round(n, 3).tolist()))
print('LEGOPHYS body', K, st['bodies'][K].get('part_id', st['bodies'][K].get('name')))
for k, v in sorted(L.items(), key=lambda x: str(x[0])):
    t = [x for x in v if x[0] < 0.5]
    print(' ', k, 'rows', len(v), 'touching', len(t), sorted(t)[:6])
bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": False} for (m, x, q) in sc.items]
spec = {"dt": 0.002, "steps": 1, "record_every": 1, "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0},
        "bodies": bodies, "dump_body": K, "dump_ticks": 1, "tube_segments": segs}
out = subprocess.run([oracles.rapier_binary()], input=json.dumps(spec), capture_output=True, text=True, check=True)
for line in out.stderr.splitlines():
    if not line.startswith('{'): continue
    by = {}
    for r in json.loads(line)['rows']:
        k = 'table' if r['other'] == -1 else r['other']
        by.setdefault(k, []).append((round(r['dist'] * 1e6, 1), [r.get('sub_self'), r.get('sub_other')], np.round(np.array(r['point']) * 1e3, 2).tolist(), np.round(r['normal'], 3).tolist()))
    print('RAPIER body', K, 'tube_segments', segs)
    for k, v in sorted(by.items(), key=lambda x: str(x[0])):
        t = [x for x in v if x[0] < 0.5]
        print(' ', k, 'points', len(v), 'touching', len(t), sorted(t)[:6])
