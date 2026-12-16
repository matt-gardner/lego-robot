"""Post-pass: cold rebuild of every settle-triage state on an extra build (e.g. 0.6.12 candidate L13-top).
usage: settle_cold_extra.py LABEL settle-triage.jsonl OUT.jsonl  (run with the extra build's python).
Same metric as settle_triage.py (max displacement in the 2nd of 2 s, whole pile). Skips states already in OUT."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
import legophys
from lp_scene import Scene, DT
label, src, out = sys.argv[1:4]
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
done = {json.loads(l)["state"] for l in open(out)} if os.path.exists(out) else set()
NB = int(2.0 / DT) // 25
for r in map(json.loads, open(src)):
    if r["state"] in done:
        continue
    S = json.load(open(r["state"]))
    sc = Scene()
    for x in S["bodies"]:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    w = sc.build(); w.set_velocities([b["vel"] for b in S["bodies"]])
    try:
        X = []
        for _ in range(NB):
            w.step(25); X.append(np.array(w.poses())[:, :3])
        X = np.array(X); h = NB // 2
        mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
        L, i = float(mv.max()), int(np.argmax(mv))
    except Exception as e:
        L, i = None, str(e)[-200:]
    open(out, "a").write(json.dumps({"state": r["state"], "attempt": r["attempt"], "label": label, "native": nat,
                                     "Lc": L, "worst": i}) + "\n")
