"""LATE-SETTLE extra time: from each failed attempt's end state, continue until the generator's settle check
passes (configure_settlement(1.0 s, max_motion 1e-4 m), criterion 'path', checked every 1/30 s as the generator),
capped at CAP s. Mode warm (own build, restore world.snapshot) or cold (portable state on the running build).
usage: late_settle.py warm|cold CAP report.json OUT.jsonl   (run with the build's python)"""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
import legophys
from lp_scene import Scene
mode, cap, rep, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
root = "/mnt/dockyard/lego-robot-data/lego-canonical/"
done = set()
if os.path.exists(out):
    done = {(json.loads(l)["attempt"], json.loads(l)["mode"], json.loads(l)["native"]) for l in open(out)}
for r in json.load(open(rep))["rows"]:
    if r["class"] != "LATE-SETTLE" or (r["attempt"], mode, nat[:8]) in done:
        continue
    att = root + r["attempt"]
    pj = json.load(open(att + "/pile.json"))
    if mode == "warm":
        if pj["engine"]["native_sha256"] != nat:
            continue
        w = legophys.World.restore(open(att + "/world.snapshot", "rb").read())
    else:
        S = json.load(open(r["state"]))
        sc = Scene()
        for x in S["bodies"]:
            p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
        w = sc.build(); w.set_velocities([b["vel"] for b in S["bodies"]])
    w.configure_settlement(1., max_motion_m=1e-4)
    every = max(1, round(1 / 30 / w.dt)); t0 = w.time; extra = None
    while w.time - t0 < cap:
        w.step(every)
        if w.time - t0 > 1.0 and w.settlement(criterion="path")["settled"]:
            extra = w.time - t0; break
    open(out, "a").write(json.dumps({"attempt": r["attempt"], "mode": mode, "native": nat[:8], "extra_s": extra,
                                     "cap_s": cap, "simulated_s_in_attempt": None}) + "\n")
