"""s203: per-tick drift of #21 and #9 in legophys and Rapier (current FASTTESTS_GEOM_TOL), first N ticks."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracles
from frozen import load_state, extract
HERE = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
st = load_state(f"{HERE}/states/s203_tick14000.json")
sc, ids, _ = extract(st, [21], frozen=[2, 6, 32], dynamic=[9])
frm = oracles.rapier_run(sc, N, record_every=1, extra={"friction_model": "coulomb"})
R = np.array([[b[:3] for b in f["bodies"]] for f in frm])
w = sc.build()
P0 = np.array(w.poses())[:, :3]
L = []
for k in range(N):
    w.step(1)
    L.append(np.array(w.poses())[:, :3])
L = np.array(L)
a, b = ids[21], ids[9]
print("tick  lp#21  lp#9   rap#21  rap#9 (mm)   lp#21 dir")
for k in range(0, N, 5):
    d = (L[k, a] - P0[a]) * 1e3
    print(f"{k+1:4d} {np.linalg.norm(d):7.4f} {np.linalg.norm(L[k,b]-P0[b])*1e3:7.4f} "
          f"{np.linalg.norm(R[min(k+1,len(R)-1),a]-R[0,a])*1e3:7.4f} {np.linalg.norm(R[min(k+1,len(R)-1),b]-R[0,b])*1e3:7.4f}  {np.round(d,4).tolist()}")
