"""Which leaf gives the phantom: query each single shape of MANIFEST at POSE (+dz, yaw) on the table.
usage: phantom_leaf.py MANIFEST.json x y z qw qx qy qz [dz] [yaw]"""
import json, sys
import numpy as np
import legophys
M = json.load(open(sys.argv[1]))
x = [float(v) for v in sys.argv[2:9]]
dz = float(sys.argv[9]) if len(sys.argv) > 9 else 1e-7
yaw = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
a = np.array(x[3:7]); c, s = np.cos(yaw / 2), np.sin(yaw / 2)
w1, x1, y1, z1 = c, 0, 0, s; w2, x2, y2, z2 = a
q = [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]
for i, s_ in enumerate(M['shapes']):
    m = dict(M); m['shapes'] = [t for j, t in enumerate(M['shapes']) if j != i]
    try:
        w = legophys.World.from_catalog_part(json.dumps(m), xyz=[x[0], x[1], x[2] + dz], wxyz=q)
        r = w.current_contacts_with_methods()
    except Exception as e:
        r = repr(e)[:80]
    print(i, s_['kind'], r)
