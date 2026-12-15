"""068 hard-motion cases: export portable pre-onset whole-pile states and test cold reproduction.
export (on the build that wrote the snapshot):  python hard068.py export SEED TICK
probe  (any wheel with set_velocities):          python hard068.py probe SEED TICK SECONDS
"""
import json, os, sys
import numpy as np

B = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/regen068"
HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "states")


def export(seed, tick):
    import legophys, hashlib
    d = os.path.join(B, f"s{seed}")
    w = legophys.World.restore(open(os.path.join(d, f"tick{tick}.snapshot"), "rb").read())
    names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
    pieces = os.path.join(d, "run", "pieces")
    bodies = [{"id": i + 1, "name": n, "manifest_path": os.path.join(pieces, n + ".json"), "pose_xyz_wxyz": list(map(float, p)),
               "vel": list(map(float, v))} for i, (n, p, v) in enumerate(zip(names, w.poses(), w.velocities()))]
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    out = os.path.join(S, f"hard068_s{seed}_t{tick}.json")
    json.dump({"schema": "fasttests-pile-state-v1", "source": d, "tick": tick, "native_sha256": nat, "bodies": bodies}, open(out, "w"))
    print("exported", out, len(bodies))


def run(path, seconds, every=5):
    """Cold whole-pile rebuild from poses+velocities; returns per-chunk worst overlap/speeds and lost bodies."""
    sys.path.insert(0, HERE)
    from lp_scene import DT, Scene, max_overlap
    st = json.load(open(path))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    has_v = hasattr(w, "set_velocities")
    if has_v:
        w.set_velocities([b["vel"] for b in st["bodies"]])
    res = {"velocities": has_v, "ov_mm": 0.0, "lin": 0.0, "ang": 0.0, "lost": [], "t_worst": None}
    for k in range(int(seconds / DT) // every):
        try:
            w.step(every)
        except Exception as e:  # lost/ejected body panics
            res["error"] = repr(e)[:200]; res["lost"].append("panic"); break
        V = np.asarray(w.velocities()); P = np.asarray(w.poses())
        ov = max_overlap(w) * 1e3; lin = float(np.linalg.norm(V[:, :3], axis=1).max()); ang = float(np.linalg.norm(V[:, 3:], axis=1).max())
        if ov > res["ov_mm"]:
            res["ov_mm"], res["t_worst"] = ov, (k + 1) * every * DT
        res["lin"] = max(res["lin"], lin); res["ang"] = max(res["ang"], ang)
        lost = np.where((np.abs(P[:, :2]).max(1) > 0.25) | (P[:, 2] < -0.05))[0]
        if len(lost):
            res["lost"] = [int(i) + 1 for i in lost]; break
    return res


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(int(sys.argv[2]), int(sys.argv[3]))
    else:
        r = run(os.path.join(S, f"hard068_s{sys.argv[2]}_t{sys.argv[3]}.json"), float(sys.argv[4]))
        print(json.dumps(r))
