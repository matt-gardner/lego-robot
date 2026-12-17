"""Step a cold rebuild N ticks (for native stderr diagnostics). usage: cold_steps.py PILEDIR N"""
import json, os, sys
sys.path.insert(0, "/workspace/lp-mr/rust/legophys/fasttests")
from lp_scene import Scene
d = sys.argv[1]; N = int(sys.argv[2]); sd = os.path.dirname(d.rstrip("/"))
pj = json.load(open(d + "/pile.json"))
mans = [json.load(open(f"{sd}/pieces/{p['part_id']}.json")) for p in pj["plan"]]
sc = Scene()
for m, ps in zip(mans, pj["final_poses_xyzwxyz"]): sc.add(m, ps[:3], ps[3:])
w = sc.build()
for g in pj.get("static_geometry", []): w.add_static_box(g["pos"], g["half_size"], g["quat"], None)
for c_, h_ in ((pj.get("scene") or {}).get("rim") or {}).get("boxes", []):
    w.add_static_box([float(v) for v in c_], [float(v) for v in h_], [1., 0., 0., 0.])
for t in range(N):
    print(f"TICK {t+1}", file=sys.stderr, flush=True)
    w.step(1)
