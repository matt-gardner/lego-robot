"""Collapse trace: cold rebuild, per K ticks list bodies whose displacement from start first exceeds thresholds
(0.05, 0.5, 2 mm), with their contacts (partner, subshapes, gap um) at the moment they cross 0.05 mm.
usage: collapse_trace.py PILEDIR TICKS K   (env passthrough)"""
import json, os, sys
sys.path.insert(0, "/workspace/lp-mr/rust/legophys/fasttests")
import numpy as np
from lp_scene import Scene
d = sys.argv[1]; T = int(sys.argv[2]); K = int(sys.argv[3])
sd = os.path.dirname(d.rstrip("/"))
pj = json.load(open(d + "/pile.json"))
mans = [json.load(open(f"{sd}/pieces/{p['part_id']}.json")) for p in pj["plan"]]
sc = Scene()
for m, ps in zip(mans, pj["final_poses_xyzwxyz"]): sc.add(m, ps[:3], ps[3:])
w = sc.build()
for g in pj.get("static_geometry", []): w.add_static_box(g["pos"], g["half_size"], g["quat"], None)
for c_, h_ in ((pj.get("scene") or {}).get("rim") or {}).get("boxes", []):
    w.add_static_box([float(v) for v in c_], [float(v) for v in h_], [1., 0., 0., 0.])
nm = lambda e: "table" if e == 0 else (f"{mans[e-1]['part_id']}#{e-1}" if e - 1 < len(mans) else "static")
P0 = np.asarray(w.poses()).copy(); crossed = {0.05: set(), 0.5: set(), 2.0: set()}
for t in range(K, T + 1, K):
    w.step(K)
    P = np.asarray(w.poses()); D = np.linalg.norm(P[:, :3] - P0[:, :3], axis=1) * 1e3
    for th in crossed:
        new = [i for i in np.argsort(-D) if D[i] > th and i not in crossed[th]]
        for i in new:
            crossed[th].add(i)
            line = f"t{t} {nm(i+1)} crossed {th} mm (disp {D[i]:.3f}, dz {(P[i,2]-P0[i,2])*1e3:+.3f})"
            if th == 0.05:
                cs = sorted((round(c["signed_gap_m"] * 1e6, 1), nm(c["pair"][0] if c["pair"][1] == i + 1 else c["pair"][1]), tuple(c["subshapes"]))
                            for c in w.cached_pile_contact_geometry() if (i + 1) in c["pair"] and c["signed_gap_m"] < 2e-5)
                line += f" contacts {cs[:8]}"
            print(line, flush=True)
print("final top movers mm:", [(nm(i + 1), round(float(D[i]), 2)) for i in np.argsort(-D)[:8]])
