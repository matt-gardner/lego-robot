"""Energy trace for one catalog part/orientation (read-only API).
usage: energy_part.py MANIFEST ORIENT START_Z SECONDS EVERY_TICKS"""
import json, math, sys
import numpy as np
import legophys as l
ROT = {'tip_x_90': ([1, 0, 0], 90), 'tip_y_90': ([0, 1, 0], 90), 'tip_xy_45': ([1, 1, 0], 45), 'upright': ([1, 0, 0], 0)}
ax, deg = ROT[sys.argv[2]]; n = math.sqrt(sum(a * a for a in ax)); s = math.sin(math.radians(deg) / 2)
q = [math.cos(math.radians(deg) / 2)] + [a / n * s for a in ax]
w = l.World.from_catalog_part(open(sys.argv[1]).read(), xyz=[0, 0, float(sys.argv[3])], wxyz=q)
p = w.body_mass_properties()[0]; M = p['mass_kg']; I = np.array(p['tensor_kg_m2']); c = np.array(p['center_of_mass_m'])
def rot(q):
    a, b, cc, d = q
    return np.array([[1-2*(cc*cc+d*d), 2*(b*cc-a*d), 2*(b*d+a*cc)], [2*(b*cc+a*d), 1-2*(b*b+d*d), 2*(cc*d-a*b)], [2*(b*d-a*cc), 2*(cc*d+a*b), 1-2*(b*b+cc*cc)]])
every = int(sys.argv[5])
for k in range(int(float(sys.argv[4]) / (0.002 * every))):
    w.step(every)
    pose = w.poses()[0]; v = np.array(w.velocities()[0])
    R = rot(pose[3:]); com = np.array(pose[:3]) + R @ c
    ke = 0.5 * M * v[:3] @ v[:3] + 0.5 * v[3:] @ (R @ I @ R.T) @ v[3:]
    print(w.tick, 'E_uJ %.4f KE_uJ %.4f comz_mm %.4f' % ((ke + M * 9.81 * com[2]) * 1e6, ke * 1e6, com[2] * 1e3),
          'axis', np.round(R[:, 2], 4), 'v', np.round(v[:3] * 1e3, 2), 'w', np.round(v[3:], 3), w.solver_contact_methods())
