"""Re-run the legophys local-subset release (Ls, same metric as triage_eject.py) on triaged states with the
current interpreter's legophys. usage: rerun_ls.py TRIAGE_JSONL... > out.jsonl  (env passes through, e.g.
LEGOPHYS_SPEC_ARM_A=1)."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
import legophys
from lp_scene import Scene, DT
N = int(round(0.3 / DT))
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)):
        S = json.load(open(r["state"])); bi = r["plan_index"]
        xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
        sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[bi]) < 0.15]
        si = sub.index(bi); sb = [S["bodies"][k] for k in sub]
        sc = Scene()
        for x in sb:
            p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
        w = sc.build(); w.set_velocities([b["vel"] for b in sb])
        X = [np.asarray(w.poses())[si][:3]]
        try:
            for _ in range(N):
                w.step(1); X.append(np.asarray(w.poses())[si][:3])
            X = np.array(X); ls = float((np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT).max())
        except Exception as e:
            ls = None
        print(json.dumps({"pile": r["run"][-30:] + "/" + r["pile"], "native": nat, "env_spec_arm_a": os.environ.get("LEGOPHYS_SPEC_ARM_A"),
                          "Ls_orig": r["Ls"][0], "Ls": ls, "RH": r["RH"][0], "ratio": None if ls is None else ls / max(r["RH"][0], 1e-9),
                          "class_orig": r["class"]}), flush=True)
