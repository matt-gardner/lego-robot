"""Does the rocking pump persist on a build? For the generator's worst-path body: continue 5 s from (a) World.restore
of the generator snapshot (cross-load on a non-0.6.12 build: DIAGNOSTIC) and (b) a cold rebuild from the snapshot's
poses + velocities + static boxes (like-for-like). Reports KE (uJ, exact from engine velocities) per 0.5 s bin,
and the path of that body in the last 1 s.
usage: python ke_continue.py ATTEMPT_DIR TAG [seconds=5]"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys
from lp_scene import Scene, quat_rot
d, tag = sys.argv[1], sys.argv[2]; S = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
pj = json.load(open(os.path.join(d, "pile.json"))); i = pj["settlement"]["worst_path_index"]
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
w0 = legophys.World.restore(open(os.path.join(d, "world.snapshot"), "rb").read())
names = [p["name"].split("#")[0] for p in w0.body_mass_properties()]
pieces = os.path.join(os.path.dirname(d), "pieces")
P0, V0 = np.asarray(w0.poses()), np.asarray(w0.velocities())
JIT = os.environ.get("KC_JITTER")           # jitter seed: all positions += N(0, 1e-6 m) in the cold arm (basin test)
sc = Scene()
rng = np.random.default_rng(int(JIT)) if JIT else None
for nm, p in zip(names, P0):
    xyz = list(p[:3]) if rng is None else list(np.asarray(p[:3]) + rng.normal(0, 1e-6, 3))
    sc.add(json.load(open(os.path.join(pieces, nm + ".json"))), xyz, list(p[3:7]))
c = sc.build()
for sb in w0.static_boxes():
    c.add_static_box(list(sb[1]), list(sb[2]), list(sb[3]), sb[4])
c.set_velocities([list(v) for v in V0])
mp = w0.body_mass_properties()[i]; m, I = mp["mass_kg"], np.array(mp["tensor_kg_m2"])
def run(w):
    n = int(S / 0.002); ke, X = [], []
    for k in range(n):
        w.step(1)
        P = np.asarray(w.poses())[i]; V = np.asarray(w.velocities())[i]; R = np.asarray(quat_rot(P[3:]))
        ke.append((0.5 * m * V[:3] @ V[:3] + 0.5 * V[3:] @ (R @ I @ R.T) @ V[3:]) * 1e6); X.append(P[:3])
    ke = np.array(ke); X = np.array(X)
    return {"KE_bins": [round(float(ke[j:j + 250].mean()), 4) for j in range(0, n, 250)],
            "last1s_path_mm": float(np.linalg.norm(np.diff(X[-500:], axis=0), axis=1).sum() * 1e3)}
out = {"attempt": os.path.basename(d), "part": pj["plan"][i]["part_id"], "tag": tag, "native": nat, "jitter": JIT,
       "restore_crossload_diagnostic": None if JIT else run(w0), "cold_from_snapshot": run(c)}
print(json.dumps(out))
