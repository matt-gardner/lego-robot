"""s1860 3005pwc knife-edge wobble regression (coordinator; production seed 1860, piles-rust-v13-0616-list26).
Fixture fixtures/s1860_tick7300.snapshot: World.save() of production's deterministic regeneration at tick 7300
(t = 14.6 s, after the last spawn; restoring it on 0.6.16 reproduces the production recording within 1 um).
3005pwc (pose index 122) lies on its side on the stud tops of plan index 106 on only 2 rows with the COM ~4 mm above
the line through them, and on 0.6.16 it rocks about that line at 9.6 Hz with constant amplitude (KE 0.54 nJ per
half-cycle) until 33.6 s: warm-started contact impulses act as a lossless spring (bisect: DIAG_NO_WARM kills it).
Gates over 2.0 s from the restore:
  (1) max |omega| of 3005pwc over the last 0.2 s < 0.05 rad/s (stopped within 2 s);
  (2) >= 3 distinct support subshape pairs carrying impulse at the end;
  (3) positive-gap rows carry <= 50% of the part's weight impulse per tick, as the MEAN over the final 0.2 s
      (coordinator: single-tick redistribution between coincident witnesses under cold PGS is noise, not support).
Restore note: the fixture is a 0.6.16 (format < 10) save. Newer wheels restore it with empty A2 nstale fields
(format-10 adds them), and pre-format-10 rc-0618 builds (e.g. xr2) diverge 1e-8 m at the first tick after restore;
poses/velocities/time restore bit-identically everywhere. Acceptable for these physical gates (coordinator).
Reference results: stock 0.6.16 FAIL (|w| 0.27, 2 pairs, positive-gap share 106%); 0.6.16 + LEGOPHYS_DIAG_NO_WARM
PASS (|w| 0.011, 3 pairs, share 12%); 0.6.16 + LEGOPHYS_ROLLING_LIVE_BOUND FAIL (|w| 0 but 2 pairs, share 105%).
usage: s1860_regression.py   (prints the result dict)"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(HERE, "fixtures", "s1860_tick7300.snapshot")
I = 122; EID = I + 1


def run(T=2.0):
    import legophys
    w = legophys.World.restore(open(SNAP, "rb").read())
    m = w.body_mass_properties()[I]["mass_kg"]; wimp = m * 9.81 * w.dt
    n = round(T / w.dt); tail = round(0.2 / w.dt); om = []; share = []
    for k in range(n):
        w.step(1)
        om.append(float(np.linalg.norm(np.asarray(w.velocities())[I][3:])))
        if k >= n - tail:
            rows = [c for c in w.cached_pile_contact_geometry() if EID in c["pair"]]
            share.append(sum(float(np.linalg.norm(c["solver_impulse_world_ns"])) for c in rows if c["signed_gap_m"] > 0) / wimp)
    rows = [c for c in w.cached_pile_contact_geometry() if EID in c["pair"]]
    loaded = [c for c in rows if np.linalg.norm(c["solver_impulse_world_ns"]) > 1e-12]
    pairs = sorted({tuple(c["subshapes"]) for c in loaded})
    w_tail = max(om[-tail:]); spec_mean = float(np.mean(share))
    ok = w_tail < 0.05 and len(pairs) >= 3 and spec_mean <= 0.5
    return dict(passed=bool(ok), metric=w_tail, limit=0.05, unit="rad/s max |omega| of 3005pwc over the last 0.2 s",
                details=dict(support_pairs=len(pairs), pairs=[list(map(int, p)) for p in pairs],
                             positive_gap_weight_share_mean_last_0p2s=spec_mean, positive_gap_weight_share_max_tick=float(max(share)),
                             omega_peak_first_0p2s=max(om[:tail]),
                             config=getattr(legophys, "CONFIG", None), env={k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")}))


if __name__ == "__main__":
    print(json.dumps(run()))
