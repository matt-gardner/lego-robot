"""Energy trend of helper B's tilted solid-cylinder case (read-only API, body-frame tensor).
usage: energy_cylinder_f1.py CASE(0|1) SECONDS"""
import json, math, sys
import numpy as np
import legophys as l
m = json.load(open('/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces/127.json'))
s = m['shapes'][0]
m['shapes'] = [{'kind': 'cylinder', 'pose': s['pose'], 'radius_m': s['outer_radius_m'], 'half_length_m': s['half_length_m']}]
h = math.sqrt(.5)
q = ([h, h, 0, 0], [0.69, 0.69, 0.2, 0.1])[int(sys.argv[1])]
n = math.sqrt(sum(x * x for x in q)); q = [x / n for x in q]
w = l.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=q)
p = w.body_mass_properties()[0]; M = p['mass_kg']; I = np.array(p['tensor_kg_m2']); c = np.array(p['center_of_mass_m'])
def rot(q):
    a, b, cc, d = q
    return np.array([[1-2*(cc*cc+d*d), 2*(b*cc-a*d), 2*(b*d+a*cc)], [2*(b*cc+a*d), 1-2*(b*b+d*d), 2*(cc*d-a*b)], [2*(b*d-a*cc), 2*(cc*d+a*b), 1-2*(b*b+cc*cc)]])
for k in range(int(float(sys.argv[2]) / 0.1)):
    w.step(50)
    pose = w.poses()[0]; v = np.array(w.velocities()[0])
    R = rot(pose[3:]); com = np.array(pose[:3]) + R @ c
    Iw = R @ I @ R.T
    ke = 0.5 * M * v[:3] @ v[:3] + 0.5 * v[3:] @ Iw @ v[3:]
    pe = M * 9.81 * com[2]
    axis = R @ np.array([0, 0, 1.])
    print(round(w.time, 1), 'E_uJ', round((ke + pe) * 1e6, 4), 'KE_uJ', round(ke * 1e6, 5), 'comz_um', round(com[2] * 1e6, 2), 'axis_z', round(axis[2], 5), 'w', [round(x, 4) for x in v[3:]])
