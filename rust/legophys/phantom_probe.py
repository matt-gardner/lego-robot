"""Phantom probe: one catalog part at a pose on the table; cold query depth vs small pose perturbations.
usage: phantom_probe.py MANIFEST.json x y z qw qx qy qz   (wheel on PYTHONPATH)"""
import json, sys
import numpy as np
import legophys
m = open(sys.argv[1]).read()
x = [float(v) for v in sys.argv[2:9]]
def q(dz=0.0, yaw=0.0):
    w = legophys.World.from_catalog_part(m, xyz=[x[0], x[1], x[2] + dz], wxyz=list(rot(yaw)))
    return [r for r in w.current_contacts_with_methods()]
def rot(yaw):
    a = np.array(x[3:7]); c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    b = np.array([c, 0, 0, s])
    w1, x1, y1, z1 = b; w2, x2, y2, z2 = a
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]
for dz in (0.0, 1e-7, 1e-6, 1e-5, -1e-6, -1e-5):
    print('dz', dz, q(dz))
for yaw in (1e-4, 1e-3, 0.01):
    print('yaw', yaw, q(0, yaw))
