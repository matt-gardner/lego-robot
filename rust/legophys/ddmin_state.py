"""ddmin over bodies of an exported state: keep the target, drop others while the
target's displacement over T s stays > THR mm (cold rebuild, zero velocity).
Also requires every kept non-target body to move < KEEPTHR mm (no collapsing
subsets). usage: ddmin_state.py STATE.json T THR_MM OUT.json"""
import json, sys
from pathlib import Path
import numpy as np
import legophys as l
s = json.loads(Path(sys.argv[1]).read_text()); T = float(sys.argv[2]); thr = float(sys.argv[3]) / 1e3; out = Path(sys.argv[4])
tgt = s['target']; byid = {b['id']: b for b in s['bodies']}; KEEPTHR = thr / 2
texts = {}
def run(keep):
    w = None; idx = {}
    for i in sorted(set(keep) | {tgt}):
        b = byid[i]; t = texts.setdefault(i, Path(b['manifest_path']).read_text()); p = b['pose_xyz_wxyz']
        if w is None: w = l.World.from_catalog_part(t, xyz=p[:3], wxyz=p[3:]); idx[i] = 1
        else: idx[i] = w.add_catalog_part(t, p[:3], p[3:])
    P0 = np.asarray(w.poses())[:, :3]
    w.step(round(T / w.dt))
    d = np.linalg.norm(np.asarray(w.poses())[:, :3] - P0, axis=1)
    dt_ = d[idx[tgt] - 1]; others = max([d[idx[i] - 1] for i in idx if i != tgt], default=0.)
    return dt_, others
def ok(keep):
    a, o = run(keep); good = a > thr and o < max(KEEPTHR, a / 3)
    print(len(keep), 'target_mm', round(a * 1e3, 4), 'others_max_mm', round(o * 1e3, 4), 'OK' if good else '-', flush=True)
    return good
keep = [i for i in byid if i != tgt]
assert ok(keep), 'full state does not reproduce'
n = 2
while len(keep) >= 1:
    chunk = max(1, len(keep) // n); reduced = False
    for st in range(0, len(keep), chunk):
        trial = keep[:st] + keep[st + chunk:]
        if ok(trial):
            keep, n, reduced = trial, max(n - 1, 2), True; break
    if not reduced:
        if chunk == 1: break
        n = min(len(keep), n * 2)
a, o = run(keep)
out.write_text(json.dumps(dict(source=sys.argv[1], target=tgt, keep=sorted(keep), T=T, target_disp_mm=a * 1e3, others_max_mm=o * 1e3,
                               parts={i: byid[i]['part_id'] for i in sorted(keep) + [tgt]}), indent=1))
print('MINIMAL', sorted(keep), 'target', tgt, round(a * 1e3, 4), 'mm')
