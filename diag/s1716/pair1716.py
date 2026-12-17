"""Dump ledger rows of one pair per tick. usage: pair1716.py SNAP N A B (0-based bodies)"""
import sys, numpy as np, legophys
snap, N, A, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
w = legophys.World.restore(open(snap, "rb").read()); w.configure_impulse_ledger()
mp = w.body_mass_properties()
print("A", A, mp[A]["mass_kg"], "B", B, mp[B]["mass_kg"])
first = True
for k in range(N):
    w.step(1)
    V = np.asarray(w.velocities())
    led = w.impulse_ledger(body_id=A + 1)["last_native_interval"]
    rows = [p for p in led.get("pairs", []) if {p["a"].get("body_id"), p["b"].get("body_id")} == {A + 1, B + 1}]
    if first and rows: print("row keys", sorted(rows[0].keys())); first = False
    net = np.zeros(3); s = 0
    out = []
    for p in rows:
        J = np.array(p["impulse_on_b_world_ns"]) * (1 if p["b"].get("body_id") == A + 1 else -1)
        net += J; s += np.linalg.norm(J)
        out.append((p["producer"], round(p["signed_gap_m"] * 1e6, 1), np.round(np.array(p.get("normal_world", p.get("normal", [0, 0, 0]))), 2).tolist(), np.round(J * 1e3, 2).tolist()))
    print(f"t {w.time:.3f} vA {np.linalg.norm(V[A,:3])*1e3:.0f} wA {np.linalg.norm(V[A,3:]):.1f} vB {np.linalg.norm(V[B,:3])*1e3:.0f} wB {np.linalg.norm(V[B,3:]):.1f} rows {len(rows)} sum|J| {s*1e3:.2f} net {np.round(net*1e3,3).tolist()} mNs")
    if s > 1e-3:
        for o in out: print("    ", o)
