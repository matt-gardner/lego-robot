"""Multi-body static-equilibrium feasibility LP (second oracle for PHYSICAL movers).

Extends Physics A's static_lp.py (per-body Coulomb LP, partners fixed) to the mover plus its
contact neighbourhood: free set = mover + bodies within DEPTH contact hops (solver-eligible rows),
everything else (outer ring + table) fixed. Unknowns: (fn, t1, t2) per solver-eligible row touching
a free body. Equalities: force + torque balance (about COM) of every free body under gravity.
Friction: inner 16-facet polygon of the cone, mu = max(catalog mu of the pair), table mu = 1.
Bisection on the uniform cone fraction s (|t| <= s*mu*fn); reports s_min (inf if infeasible at s=1).
Rows come from cached_pile_contact_geometry after restoring the snapshot and stepping STEP ticks
(default 1, same as A's tool) on the build that wrote the snapshot.

Classification (coordinator rule): s_min < 0.9 -> SOLVER (a static solution exists; both engines
miss it); otherwise stays PHYSICAL.
usage: python static_lp_multi.py OUT.jsonl CASES.json [DEPTH=1] [STEP=1]
CASES.json: [{"case":..,"snapshot":..,"body":1-based}, ...]
"""
import json, math, sys, time
import numpy as np
from scipy.optimize import linprog
import legophys

K = 16
G = 9.81


def rot(q):
    a, b, c, e = q
    return np.array([[1 - 2 * (c * c + e * e), 2 * (b * c - a * e), 2 * (b * e + a * c)],
                     [2 * (b * c + a * e), 1 - 2 * (b * b + e * e), 2 * (c * e - a * b)],
                     [2 * (b * e - a * c), 2 * (c * e + a * b), 1 - 2 * (b * b + c * c)]])


def analyse(snapshot, mover, depth=1, step=1):
    w = legophys.World.restore(open(snapshot, "rb").read())
    w.step(step)
    P = np.asarray(w.poses()); mp = w.body_mass_properties()
    R = [rot(p[3:]) for p in P]
    mu = [1.0] + [m["friction"] for m in mp]
    com = [None] + [P[i][:3] + R[i] @ np.array(mp[i]["center_of_mass_m"]) for i in range(len(mp))]
    rows = []
    for r in w.cached_pile_contact_geometry():
        if not r["solver_eligible"]:
            continue
        a, c = r["pair"]
        # world point / normal from body2 (always a dynamic body); n = force direction on c
        p = R[c - 1] @ np.array(r["point_body2_m"]) + P[c - 1][:3]
        n = -(R[c - 1] @ np.array(r["normal_body2"]))
        rows.append((a, c, p, n / np.linalg.norm(n), max(mu[a], mu[c])))
    free = {mover}
    for _ in range(depth):
        free |= {x for a, c, *_ in rows if a in free or c in free for x in (a, c) if x}
    free = sorted(free); fi = {b: k for k, b in enumerate(free)}
    use = [r for r in rows if r[0] in fi or r[1] in fi]
    nv = 3 * len(use)
    A = np.zeros((6 * len(free), nv)); beq = np.zeros(6 * len(free))
    for b in free:
        beq[6 * fi[b] + 2] = G * mp[b - 1]["mass_kg"]       # contact forces must cancel gravity
    for j, (a, c, p, n, m) in enumerate(use):
        t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < .9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        for body, sgn in ((c, 1.0), (a, -1.0)):
            if body not in fi:
                continue
            k = 6 * fi[body]; rr = p - com[body]
            for q, v in enumerate((n, t1, t2)):
                A[k:k + 3, 3 * j + q] += sgn * v; A[k + 3:k + 6, 3 * j + q] += sgn * np.cross(rr, v)
    scale = 1.0 / max(1e-12, np.abs(beq).max())                  # normalise to O(1)
    cth = np.cos(np.arange(K) * 2 * math.pi / K); sth = np.sin(np.arange(K) * 2 * math.pi / K)

    def feasible(s):
        Ub = np.zeros((K * len(use), nv))
        for j, (*_, m) in enumerate(use):
            Ub[K * j:K * j + K, 3 * j] = -s * m * math.cos(math.pi / K)
            Ub[K * j:K * j + K, 3 * j + 1] = cth; Ub[K * j:K * j + K, 3 * j + 2] = sth
        bounds = [(0, None) if q % 3 == 0 else (None, None) for q in range(nv)]
        r = linprog(np.zeros(nv), A_ub=Ub, b_ub=np.zeros(len(Ub)), A_eq=A * 1.0, b_eq=beq * scale,
                    bounds=bounds, method="highs", options={"time_limit": 30.0})
        if r.status == 1:
            raise TimeoutError
        return r.status == 0
    out = {"tick": int(w.tick), "free": len(free), "rows": len(use),
           "fixed_partners": len({x for a, c, *_ in use for x in (a, c) if x not in fi})}
    if not feasible(1.0):
        out["s_min"] = None; out["feasible_mu50"] = bool(feasible(50.0))
    else:
        lo, hi = 0.0, 1.0
        for _ in range(20):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if feasible(mid) else (mid, hi)
        out["s_min"] = round(hi, 4)
    return out


def main():
    outp, cases = sys.argv[1], json.load(open(sys.argv[2]))
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    with open(outp, "a") as f:
        for cs in cases:
            t0 = time.time()
            try:
                row = dict(cs, depth=depth, step=step, **analyse(cs["snapshot"], cs["body"], depth, step))
                s = row["s_min"]
                row["class_lp"] = "SOLVER" if s is not None and s < 0.9 else "PHYSICAL"
            except TimeoutError:
                row = dict(cs, depth=depth, step=step, s_min=None, class_lp="TIMEOUT")
            row["wall"] = round(time.time() - t0, 1)
            print(json.dumps(row), flush=True); f.write(json.dumps(row) + "\n"); f.flush()


if __name__ == "__main__":
    main()
