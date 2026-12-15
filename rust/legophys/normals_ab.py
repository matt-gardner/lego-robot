"""Contact-normal accuracy vs the f64 Rapier oracle on a whole-pile state (cold from poses).
For every touching body pair (gap < 10 um) the mean legophys normal (wheel on PYTHONPATH,
after 1 tick) is compared with Rapier's (dump of every body, 1 tick); angle = acos(|n_L.n_R|).
usage: normals_ab.py STATE_JSON OUT_JSON [max_bodies]"""
import sys, json, os, subprocess
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
import oracles, oracle_geom

st = load_state(sys.argv[1]); out = sys.argv[2]
nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build(); w.step(1)


def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])


P = np.asarray(w.poses())
L = {}
for r in w.cached_pile_contact_geometry():
    if r['signed_gap_m'] > 1e-5:
        continue
    a, c = r['pair']
    n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
    key = (a - 1 if a else -1, c - 1)  # body indices in poses order; -1 = table
    L.setdefault(tuple(sorted(key)), []).append(n)
bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": False} for (m, x, q) in sc.items]
for b in bodies:
    b["manifest"]["shapes"], _ = oracle_geom.convert(b["manifest"]["shapes"])
R = {}
for k in range(min(len(bodies), nmax)):
    spec = {"dt": 0.002, "steps": 1, "record_every": 1, "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0},
            "bodies": bodies, "dump_body": k, "dump_ticks": 1}
    o = subprocess.run([oracles.rapier_binary()], input=json.dumps(spec), capture_output=True, text=True, check=True)
    for line in o.stderr.splitlines():
        if not line.startswith('{'):
            continue
        for r in json.loads(line)['rows']:
            if r['dist'] > 1e-5:
                continue
            key = tuple(sorted((k, r['other'])))
            R.setdefault(key, []).append(np.array(r['normal']))


def mean_dir(ns):
    ref = ns[0]
    s = sum(n if n @ ref >= 0 else -n for n in ns)
    return s / np.linalg.norm(s)


rows = []
for key in sorted(set(L) & set(R)):
    if max(key) >= nmax:
        continue
    nl, nr = mean_dir(L[key]), mean_dir(R[key])
    rows.append(dict(pair=list(key), mrad=float(np.arccos(min(1.0, abs(nl @ nr))) * 1e3), n_rows_L=len(L[key]), n_rows_R=len(R[key])))
ang = np.array([r['mrad'] for r in rows])
summary = dict(state=os.path.basename(sys.argv[1]), pairs=len(rows), only_legophys=len(set(L) - set(R)), only_rapier=len(set(R) - set(L)),
               median_mrad=float(np.median(ang)) if len(ang) else None, p90_mrad=float(np.percentile(ang, 90)) if len(ang) else None,
               gt5mrad=int((ang > 5).sum()), gt100mrad=int((ang > 100).sum()))
json.dump(dict(summary=summary, rows=rows), open(out, 'w'))
print(json.dumps(summary))
