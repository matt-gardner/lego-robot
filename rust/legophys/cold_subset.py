"""Cold rebuild of an exported state (zero velocity, no warm start) keeping a subset
of bodies; report the target's path/velocity over T seconds.
usage: cold_subset.py STATE.json T [keep ids comma | all]"""
import json, sys
from pathlib import Path
import numpy as np
import legophys as l
s = json.loads(Path(sys.argv[1]).read_text()); T = float(sys.argv[2])
keep = None if len(sys.argv) < 4 or sys.argv[3] == 'all' else {int(x) for x in sys.argv[3].split(',')}
tgt = s['target']; w = None; idx = {}
for b in s['bodies']:
    if keep is not None and b['id'] not in keep and b['id'] != tgt:
        continue
    t = Path(b['manifest_path']).read_text(); p = b['pose_xyz_wxyz']
    if w is None:
        w = l.World.from_catalog_part(t, xyz=p[:3], wxyz=p[3:]); idx[b['id']] = 1
    else:
        idx[b['id']] = w.add_catalog_part(t, p[:3], p[3:])
k = idx[tgt] - 1
p0 = np.asarray(w.poses()[k][:3]); path = 0.; prev = p0
for i in range(round(T / w.dt / 10)):
    w.step(10); p = np.asarray(w.poses()[k][:3]); path += np.linalg.norm(p - prev); prev = p
    if i % 50 == 0:
        print(round(w.time, 3), 'path_mm', round(path * 1e3, 4), 'v_mm_s', [round(x * 1e3, 3) for x in w.velocities()[k][:3]])
print('bodies', len(idx), 'target path_mm', round(path * 1e3, 4), 'disp_mm', round(float(np.linalg.norm(prev - p0)) * 1e3, 4))
