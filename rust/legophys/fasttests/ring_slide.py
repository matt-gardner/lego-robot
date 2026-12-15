"""79306-f1 (single annular_tube) lying flat on the table, launched horizontally at 0.11 m/s: Coulomb friction
should stop it within ~v^2/(2 mu g) ~ 1-3 mm. s537 on ef210c0 slid at constant speed 0.4 m off the table."""
import json, sys, hashlib
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
from lp_scene import Scene
import legophys
man = json.load(open("/mnt/dockyard/lego-robot-data/outputs/pile-triage-ef210c0-v26/seed_00537/pieces/79306-f1.json"))
P = json.load(open(sys.argv[1]))["final_poses_xyzwxyz"] if len(sys.argv) > 1 else None
q = [1, 0, 0, 0]
for z0, tag in ((0.0, "z0"),):
    sc = Scene(); sc.add(man, [0, 0, 0.02], q); w = sc.build()
    w.step(500)  # settle flat
    p0 = np.asarray(w.poses())[0]
    w.set_velocities([[0.08, -0.08, 0, 0, 0, 0]])
    for _ in range(1000):
        w.step(1)
    p1 = np.asarray(w.poses())[0]; v = np.asarray(w.velocities())[0]
    print(hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8], "rest z", round(p0[2], 5),
          "slid mm", round(float(np.linalg.norm(p1[:2] - p0[:2]) * 1e3), 2), "final speed", round(float(np.linalg.norm(v[:3])), 4),
          "friction", man["material"]["friction"])
