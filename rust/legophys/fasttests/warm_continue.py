"""Warm continuation of v13 WARM-ONLY failures (coordinator): restore the generation-end world.snapshot (warm: solver
caches / contact state as generated on 0.6.12) on the python's build and continue 2 s. Settled criterion as the
generator's 'path' rule: per body, path length over a 1 s window <= 0.1 mm. Reports per seed: generation-end
worst_path / 0.1 mm (pile.json settlement), and the continued worst path in s1 (0-1 s) and s2 (1-2 s).
usage: python warm_continue.py TAG OUT.jsonl SNAPSHOT_DIR...   (dirs containing world.snapshot + pile.json)"""
import hashlib, json, os, sys
import numpy as np
import legophys
tag, out = sys.argv[1], sys.argv[2]
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
LIM = 1e-4
with open(out, "a") as f:
    for d in sys.argv[3:]:
        pj = json.load(open(os.path.join(d, "pile.json")))
        st = pj.get("settlement", {})
        rec = {"tag": tag, "native": nat, "dir": d, "gen_worst_path_mm": (st.get("worst_path_m") or float("nan")) * 1e3,
               "gen_ratio": (st.get("worst_path_m") or float("nan")) / st.get("max_motion_m", LIM),
               "gen_status": st.get("status")}
        try:
            w = legophys.World.restore(open(os.path.join(d, "world.snapshot"), "rb").read())
        except Exception as e:
            rec["error"] = repr(e)[:200]; f.write(json.dumps(rec) + "\n"); f.flush(); continue
        rec["static_boxes"] = len(w.static_boxes()) if hasattr(w, "static_boxes") else None
        if os.environ.get("WARM_MODE") == "cold":   # like-for-like control: cold rebuild from the snapshot's poses+vel
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from lp_scene import Scene
            names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
            pieces = os.path.join(os.path.dirname(d), "pieces")
            P0, V0 = np.asarray(w.poses()), np.asarray(w.velocities())
            sc = Scene()
            for nm, p in zip(names, P0):
                sc.add(json.load(open(os.path.join(pieces, nm + ".json"))), list(p[:3]), list(p[3:7]))
            c = sc.build()
            for sb in w.static_boxes():
                c.add_static_box(list(sb[1]), list(sb[2]), list(sb[3]), sb[4])
            c.set_velocities([list(v) for v in V0])
            w = c; rec["mode"] = "cold-from-snapshot"
        else:
            rec["mode"] = "restore"
        P = [np.asarray(w.poses())[:, :3]]
        for _ in range(1000):
            w.step(1); P.append(np.asarray(w.poses())[:, :3])
        P = np.array(P)
        step = np.linalg.norm(np.diff(P, axis=0), axis=2)         # (1000, n)
        p1, p2 = step[:500].sum(0), step[500:].sum(0)
        rec.update(s1_worst_path_mm=float(p1.max() * 1e3), s2_worst_path_mm=float(p2.max() * 1e3),
                   s2_worst_body=int(p2.argmax()), s2_settled=bool(p2.max() <= LIM),
                   s2_movers_over=int((p2 > LIM).sum()))
        f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)
