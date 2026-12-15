"""Extract body BODY's contact subproblem from a same-build snapshot after one step
into a JSON fixture for a PURE Rust regression (block_friction).
usage: extract_block_fixture.py PILE_DIR SNAPSHOT NATIVE_SHA BODY OUT.json"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import legophys as l
d = Path(sys.argv[1]); snap = Path(sys.argv[2]); want = sys.argv[3]; b = int(sys.argv[4]); out = Path(sys.argv[5])
assert hashlib.sha256(Path(l._native.__file__).read_bytes()).hexdigest() == want
pile = json.loads((d / 'pile.json').read_text()); pieces = d.parent / 'pieces'
w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset(snap.read_bytes()); w.step(1)
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
P = np.asarray(w.poses()); V = np.asarray(w.velocities()); MP = w.body_mass_properties()
def body(i):
    if i == 0:
        return dict(velocity=[0, 0, 0], spin=[0, 0, 0], inverse_mass=0., inverse_inertia=np.zeros((3, 3)).tolist(), com=[0, 0, 0], R=np.eye(3))
    mp = MP[i - 1]; R = rot(P[i - 1][3:])
    I = R @ np.asarray(mp['tensor_kg_m2']) @ R.T
    return dict(velocity=V[i - 1][:3].tolist(), spin=V[i - 1][3:6].tolist(), inverse_mass=1 / mp['mass_kg'], inverse_inertia=np.linalg.inv(I).tolist(),
                com=(P[i - 1][:3] + R @ np.asarray(mp['center_of_mass_m'])).tolist(), R=R)
rows = []; ids = {}
for r in w.cached_pile_contact_geometry():
    if b not in r['pair'] or not r['solver_eligible']:
        continue
    a, c = r['pair']
    for i in (a, c):
        ids.setdefault(i, body(i))
    Ba, Bc = ids[a], ids[c]
    pa = Ba['R'] @ np.asarray(r['point_body1_m']) + (P[a - 1][:3] if a else 0)
    pc = Bc['R'] @ np.asarray(r['point_body2_m']) + P[c - 1][:3]
    n = Ba['R'] @ np.asarray(r['normal_body1'])
    fr = max(MP[a - 1]['friction'] if a else 1.0, MP[c - 1]['friction'])
    rows.append(dict(pair=[a, c], arms=[(pa - np.asarray(Ba['com'])).tolist(), (pc - np.asarray(Bc['com'])).tolist()], normal=n.tolist(),
                     friction=fr, impulse=r['solver_impulse_world_ns'], gap_m=r['signed_gap_m']))
bodies = {str(i): {k: v for k, v in B.items() if k != 'R'} for i, B in ids.items()}
out.write_text(json.dumps(dict(source=dict(pile=str(d), snapshot=str(snap), native=want, tick=w.tick, body=b), bodies=bodies, rows=rows), indent=1))
print('rows', len(rows), 'bodies', sorted(ids), 'tick', w.tick)
