"""Two-body extraction of a pair from a state: print rows per subshape pair after 1 tick (wheel on PYTHONPATH).
usage: pair_rows.py STATE A B   (1-based body ids)"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
A, B = int(sys.argv[2]), int(sys.argv[3])
full = len(sys.argv) > 4 and sys.argv[4] == 'full'
sc = Scene()
ids = []
for i, b in enumerate(st['bodies']):
    if full or i + 1 in (A, B):
        p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:]); ids.append(i + 1)
w = sc.build()
a, b = ids.index(A) + 1, ids.index(B) + 1
w.step(1)
for r in w.cached_pile_contact_geometry():
    if tuple(r['pair']) == (a, b):
        print(r['subshapes'], np.round(np.array(r['point_body1_m']) * 1000, 3), np.round(r['normal_body1'], 3), '%.1f um' % (r['signed_gap_m'] * 1e6), 'imp %.2f' % (np.linalg.norm(r['solver_impulse_world_ns']) * 1e6))
for r in w.current_contacts_with_methods():
    if r[:2] == (a, b):
        print('method', r)
for bid in (A, B):
    m = json.load(open(st['bodies'][bid - 1]['manifest_path']))
    print(bid, m['part_id'], m['provenance'].get('description'), json.dumps(m['shapes'][0])[:400])
