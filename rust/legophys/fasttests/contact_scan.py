"""Contact-instability signature scan for a mover in a whole-pile state (portable, poses + velocities).
For each pair touching the mover, per tick: load-bearing rows, impulse, normal. Flags:
  DROPOUT  a pair carrying >= 20% of the mover's load has no solver row on the next tick
  FLIP     the load-bearing normal of a pair rotates > 15 deg between consecutive ticks
Reports the subshape kinds of flagged pairs.  usage: python contact_scan.py STATE BODY [TICKS=500]"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from lp_scene import Scene


def kinds(st, body, sub):
    m = json.load(open(st["bodies"][body - 1]["manifest_path"]))
    return m["part_id"] + ":" + m["shapes"][sub]["kind"] if sub < len(m["shapes"]) else "?"


def main():
    st = json.load(open(sys.argv[1])); tgt = int(sys.argv[2]); T = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    if hasattr(w, "set_velocities"):
        w.set_velocities([b.get("vel", [0] * 6) for b in st["bodies"]])
    prev = {}
    flags = {}
    spikes = 0
    for t in range(T):
        w.step(1)
        om = float(np.linalg.norm(w.velocities()[tgt - 1][3:]))
        spikes += om > 0.05
        cur = {}
        for r in w.cached_pile_contact_geometry():
            if tgt not in r["pair"] or not r["solver_eligible"]:
                continue
            o = [x for x in r["pair"] if x != tgt][0]
            imp = float(np.linalg.norm(r["solver_impulse_world_ns"]))
            sub = r["subshapes"]
            mine, other = (sub[0], sub[1]) if r["pair"][0] == tgt else (sub[1], sub[0])
            key = (o, mine, other)
            n = np.array(r["normal_body1"])  # body-1 frame; compare within pair only
            c = cur.setdefault(key, [0.0, None, 0.0])
            c[0] += imp
            if imp > c[2]:
                c[1], c[2] = n, imp
        total = sum(v[0] for v in cur.values()) or 1e-30
        for key, (imp, n, _) in prev.items():
            share = imp / (sum(v[0] for v in prev.values()) or 1e-30)
            if share >= 0.2 and key not in cur:
                flags.setdefault(key, {"DROPOUT": 0, "FLIP": 0})["DROPOUT"] += 1
            elif key in cur and n is not None and cur[key][1] is not None and share >= 0.2:
                ang = math.degrees(math.acos(max(-1, min(1, float(np.dot(n, cur[key][1]) /
                                                                  (np.linalg.norm(n) * np.linalg.norm(cur[key][1]) + 1e-30))))))
                if ang > 15:
                    flags.setdefault(key, {"DROPOUT": 0, "FLIP": 0})["FLIP"] += 1
        prev = cur
    out = {"state": os.path.basename(sys.argv[1]), "body": tgt, "name": st["bodies"][tgt - 1]["name"], "ticks": T,
           "spike_ticks": int(spikes),
           "flagged_pairs": [{"other": k[0], "other_name": st["bodies"][k[0] - 1]["name"] if k[0] > 0 else "table",
                              "mine": kinds(st, tgt, k[1]), "theirs": kinds(st, k[0], k[2]) if k[0] > 0 else "table", **v}
                             for k, v in sorted(flags.items(), key=lambda kv: -sum(kv[1].values()))[:6]]}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
