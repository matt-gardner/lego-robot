"""s225 cold probe: worst overlap pair and 1126pt0 peak spin over 1 s from a pre-onset state, on the running wheel."""
import json, sys, hashlib
import numpy as np
HERE = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests"
sys.path.insert(0, HERE)
from lp_scene import Scene
import legophys
t = sys.argv[1]
st = json.load(open(f"{HERE}/states/hard068_s225_t{t}.json"))
names = [b["name"] for b in st["bodies"]]
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); hv = hasattr(w, "set_velocities")
if hv:
    w.set_velocities([x["vel"] for x in st["bodies"]])
i = names.index("1126pt0")
worst = (0, None, None); spin = 0
for k in range(100):
    w.step(5)
    c = min(w.current_contacts_with_methods(), key=lambda r: r[2])
    if -c[2] > worst[0]:
        worst = (-c[2] * 1e3, (names[c[0] - 1] if c[0] else "table", names[c[1] - 1], c[3]), round(w.tick * 0.002, 3))
    spin = max(spin, float(np.linalg.norm(np.asarray(w.velocities())[i, 3:])))
print(hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "vel", hv, t, "worst_ov_mm", round(worst[0], 3), worst[1], "at", worst[2], "1126pt0 spin", round(spin, 1))
