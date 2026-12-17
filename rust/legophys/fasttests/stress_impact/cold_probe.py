"""First-ticks probe of a cold rebuild (rl-rest cold mode: generator order, rim, zero velocities) for one part.
Per tick: velocity, displacement; on ticks 1..K the impulse-ledger pairs of that body (partner, gap, speculative,
normal impulse) and pose corrections. Also cold-query depths at t=0 for the body's contacts.
usage: cold_probe.py PILE_DIR PART_ID [TICKS=60] [K=3]"""
import json, os, sys
import numpy as np
import legophys
pdir, part = sys.argv[1], sys.argv[2]; TK = int(sys.argv[3]) if len(sys.argv) > 3 else 60; K = int(sys.argv[4]) if len(sys.argv) > 4 else 3
sdir = os.path.dirname(pdir.rstrip("/")); pj = json.load(open(pdir + "/pile.json"))
man = json.load(open(sdir + "/manifest.json"))["parts"]
w = None
for r, p in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
    t = open(man[r["part_id"]]["manifest"]).read()
    if w is None:
        w = legophys.World.from_catalog_part(t, xyz=list(p[:3]), wxyz=list(p[3:]))
        for c, h in pj["scene"]["rim"]["boxes"]:
            w.add_static_box(list(map(float, c)), list(map(float, h)), [1., 0., 0., 0.])
    else:
        w.add_catalog_part(t, list(p[:3]), list(p[3:]))
w.set_velocities([[0.0] * 6 for _ in pj["plan"]])
ids = [r["part_id"] for r in pj["plan"]]; bi = ids.index(part); me = bi + 1
names = [p["name"] for p in w.body_mass_properties()]
print("t0 contacts of", part, [(names[(b if a == me else a) - 1] if 0 < (b if a == me else a) <= len(names) else "static", round(g * 1e3, 4), m)
                               for a, b, g, m in w.current_contacts_with_methods() if me in (a, b)])
w.configure_impulse_ledger(True)
X0 = np.asarray(w.poses())[bi, :3].copy()
for k in range(1, TK + 1):
    w.step(1)
    V = np.asarray(w.velocities())[bi]; d = (np.asarray(w.poses())[bi, :3] - X0) * 1e3
    line = f"tick {k} v_mm_s {np.round(V[:3] * 1e3, 2).tolist()} |w| {np.linalg.norm(V[3:]):.3f} disp_mm {np.round(d, 4).tolist()}"
    if k <= K or k in (10, 30, 60):
        L = w.impulse_ledger(me)["last_native_interval"]
        agg = {}
        for r in L["pairs"]:
            o = r["a"]["body_id"] if r["b"]["body_id"] == me else r["b"]["body_id"]
            sg = 1 if r["b"]["body_id"] == me else -1
            key = (names[o - 1] if 0 < o <= len(names) else "static", r["producer"], r["phase"])
            a = agg.setdefault(key, [0, np.zeros(3), []]); a[0] += 1; a[1] += sg * np.array(r["impulse_on_b_world_ns"]); a[2].append(round(r["signed_gap_m"] * 1e6, 1))
        line += "\n   " + "\n   ".join(f"{k_} rows {v[0]} J_mNs {np.round(v[1] * 1e3, 4).tolist()} gaps_um {sorted(v[2])[:3]}" for k_, v in agg.items())
        pc = [c for c in L.get("pose_corrections", [])]
        line += f"\n   pose_corrections {[ (c['producer'], np.round(np.array(c['com_translation_world_m'])*1e6,2).tolist()) for c in pc][:3]}"
    print(line)
