"""s1716 launch trace: restore a generator snapshot, step tick by tick with the impulse ledger, and for the launched
bodies print speed, the largest ledger impulses on them (producer/phase/partner/speculative/gap) and pose corrections;
plus total pile KE per tick. usage: trace1716.py SNAP N_TICKS [bodies 0-based, default 40,34,53,88]"""
import json, sys, math
import numpy as np
import legophys
snap, N = sys.argv[1], int(sys.argv[2])
W = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "40,34,53,88").split(",")]
w = legophys.World.restore(open(snap, "rb").read())
try:
    w.configure_impulse_ledger(True, substeps=True); sub = True
except TypeError:
    w.configure_impulse_ledger(); sub = False
mp = w.body_mass_properties(); M = np.array([m["mass_kg"] for m in mp])
print("restored t", w.time, "bodies", len(M), "substep ledger", sub, "version", legophys.__version__)
def ke():
    V = np.asarray(w.velocities()); return 0.5 * float((M * (V[:, :3] ** 2).sum(1)).sum())
for k in range(N):
    k0 = ke(); w.step(1); k1 = ke()
    V = np.asarray(w.velocities()); sp = np.linalg.norm(V[:, :3], axis=1)
    line = f"t {w.time:.3f} KE {k1*1e6:9.1f} uJ dKE {(k1-k0)*1e6:+8.1f} | " + " ".join(f"b{b}:{sp[b]*1e3:.0f}" for b in W)
    print(line, flush=True)
    if max(sp[b] for b in W) > 0.05:
        for b in W:
            led = w.impulse_ledger(body_id=b + 1)["last_native_interval"]
            rows = []
            for p in led.get("pairs", []):
                a_, b_ = p["a"].get("body_id"), p["b"].get("body_id")
                J = np.array(p["impulse_on_b_world_ns"]) * (1 if b_ == b + 1 else -1)
                rows.append((float(np.linalg.norm(J)), p["producer"], p["phase"], a_ if b_ == b + 1 else b_, p["speculative"], round(p["signed_gap_m"] * 1e6, 1), np.round(J * 1e3, 3).tolist()))
            rows.sort(key=lambda r: -r[0])
            pc = [(c.get("producer"), np.round(np.array(c.get("translation_m", c.get("delta_m", [0, 0, 0]))) * 1e6, 1).tolist()) for c in led.get("pose_corrections", []) if c.get("body_id") == b + 1]
            print(f"   b{b} |J|tot {sum(r[0] for r in rows)*1e3:.3f} mNs top:", [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows[:4]], "posecorr:", pc[:3], flush=True)
