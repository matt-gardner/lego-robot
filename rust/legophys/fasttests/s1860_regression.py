"""s1860 3005pwc knife-edge wobble regression (coordinator; production seed 1860, piles-rust-v13-0616-list26).
Fixture fixtures/s1860_tick7300.snapshot: World.save() of production's deterministic regeneration at tick 7300
(t = 14.6 s, after the last spawn; restoring it on 0.6.16 reproduces the production recording within 1 um).
3005pwc (pose index 122) lies on its side against plan index 106 (engine 107): in-skin rows at only 2 witness points,
a side contact (31,2) and a stud contact (35,3), 3.26 mm apart, with the COM 4.2 mm above that line on a 0.02 mm
horizontal lever (settle/com1860.py). On 0.6.16 it rocks about that line at 9.6 Hz with constant amplitude (KE 0.54
nJ per half-cycle) until 33.6 s: warm-started contact impulses act as a lossless spring (bisect: DIAG_NO_WARM kills it).
Gates over 2.0 s from the restore (coordinator, direct confirmation; replaces the >= 3 pairs / share gates of b3c9239):
  (1) max |omega| of 3005pwc over t in [1 s, 2 s] < 0.01 rad/s (at rest within 1 s);
  (2) no row with signed_gap > 5 um (outside the skin) carries impulse: the MEAN over the final 0.2 s of the summed
      |impulse| of such rows of 3005pwc is exactly 0;
  (3) the final state's in-skin rows (solver-eligible, signed_gap <= 5 um, deduplicated by witness point) admit static
      equilibrium of 3005pwc alone (all other bodies fixed): Coulomb friction mu = 0.5 PLUS rolling couples about the
      tangent axes bounded by mu_r * lambda_n with mu_r = the engine's NOMINAL_M = 0.01 mm (coordinator amendment:
      rolling resistance is part of the physical model; no torsion couple), 16-facet inscribed pyramids for both (the
      LP bracket rule's FEASIBLE side, as equilibrium_lp.py LP_PYRAMID=bracket). A knife-edge rest that needs more
      than physical friction + rolling resistance fails; a genuine two-point wedge passes.
Restore note: the fixture is a 0.6.16 (format < 10) save. Newer wheels restore it with empty A2 nstale fields
(format-10 adds them), and pre-format-10 rc-0618 builds (e.g. xr2) diverge 1e-8 m at the first tick after restore;
poses/velocities/time restore bit-identically everywhere. Acceptable for these physical gates (coordinator).
usage: s1860_regression.py   (prints the result dict)"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(HERE, "fixtures", "s1860_tick7300.snapshot")
I = 122; EID = I + 1
SKIN = 5e-6; MU = 0.5; K = 16
MU_R = float(os.environ.get("S1860_MU_R_M", "1e-5"))   # rolling resistance length: engine NOMINAL_M = 0.01 mm (coordinator)


def _qrot(q):
    a, b, c, d = q
    return np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])


def _frame(P, eid):
    if eid == 0 or eid >= 1_000_000:   # table / static leaves: centre (0, 0, -13 mm) (python.rs TABLE_CENTER_MM)
        return np.eye(3), np.array([0.0, 0.0, -0.013])
    return _qrot(P[eid - 1][3:]), np.asarray(P[eid - 1][:3])


def equilibrium(w):
    """Static-equilibrium LP of body EID on its final in-skin rows: feasible?, rows used, min mu factor if not."""
    from scipy.optimize import linprog
    P = np.asarray(w.poses()); mp = w.body_mass_properties()[I]
    Rb, tb = _frame(P, EID); com = tb + Rb @ np.asarray(mp["center_of_mass_m"]); m = mp["mass_kg"]
    cs, seen = [], set()
    for r in w.cached_pile_contact_geometry():
        if EID not in r["pair"] or not r["solver_eligible"] or r["signed_gap_m"] > SKIN:
            continue
        a, b = r["pair"]; Ra, ta = _frame(P, a)
        p = Ra @ np.asarray(r["point_body1_m"]) + ta; n = Ra @ np.asarray(r["normal_body1"]); n /= np.linalg.norm(n)
        if b != EID:
            n = -n   # force on EID: +n1 if EID is body2, -n1 if EID is body1
        key = tuple(np.round(p * 1e5)) + tuple(np.round(n, 3))
        if key in seen:
            continue
        seen.add(key); cs.append((p, n, r["signed_gap_m"], list(map(int, r["subshapes"]))))

    def feas(s):
        if not cs:
            return False
        cols = []
        for p, n, _, _ in cs:
            t1 = np.cross(n, [1, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
            dirs = [np.cos(2 * np.pi * k / K) * t1 + np.sin(2 * np.pi * k / K) * t2 for k in range(K)]
            # product generators: friction in the inscribed mu pyramid x rolling couple (tangent axes) in the
            # inscribed mu_r pyramid, both scaled by the same normal impulse -> |f_t| <= mu lambda_n, |M_roll| <= mu_r lambda_n
            for d in dirs:
                f = n + s * MU * d; M = np.cross(p - com, f)
                for e in (dirs if MU_R > 0 else [np.zeros(3)]):
                    cols.append(np.r_[f, M + s * MU_R * e])
        res = linprog(np.zeros(len(cols)), A_eq=np.array(cols).T, b_eq=np.r_[0, 0, 9.81 * m, 0, 0, 0], bounds=(0, None), method="highs")
        return res.status == 0
    ok = feas(1.0); mu_min = None
    if not ok and feas(20.0):
        lo, hi = 1.0, 20.0
        for _ in range(30):
            mid = (lo + hi) / 2; lo, hi = (lo, mid) if feas(mid) else (mid, hi)
        mu_min = MU * hi
    return ok, mu_min, [dict(gap_um=round(g * 1e6, 3), subshapes=s, point_mm=(p * 1e3).round(3).tolist()) for p, _, g, s in cs]


def run(T=2.0):
    import legophys
    w = legophys.World.restore(open(SNAP, "rb").read())
    n = round(T / w.dt); one = round(1.0 / w.dt); tail = round(0.2 / w.dt); om = []; outside = []
    for k in range(n):
        w.step(1)
        om.append(float(np.linalg.norm(np.asarray(w.velocities())[I][3:])))
        if k >= n - tail:
            outside.append(sum(float(np.linalg.norm(c["solver_impulse_world_ns"])) for c in w.cached_pile_contact_geometry()
                               if EID in c["pair"] and c["signed_gap_m"] > SKIN))
    w_late = max(om[one:]); out_mean = float(np.mean(outside))
    eq_ok, mu_min, eq_rows = equilibrium(w)
    ok = w_late < 0.01 and out_mean == 0.0 and eq_ok
    return dict(passed=bool(ok), metric=w_late, limit=0.01, unit="rad/s max |omega| of 3005pwc over t in [1 s, 2 s] (+ outside-skin impulse = 0, equilibrium LP feasible)",
                details=dict(omega_max_1_2s=w_late, omega_peak_first_0p2s=max(om[:tail]),
                             outside_skin_impulse_mean_last_0p2s_ns=out_mean, outside_skin_impulse_max_tick_ns=float(max(outside)),
                             equilibrium_feasible_mu0p5=bool(eq_ok), equilibrium_min_mu=mu_min, equilibrium_rows=eq_rows,
                             config=getattr(legophys, "CONFIG", None), env={k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")}))


if __name__ == "__main__":
    print(json.dumps(run()))
