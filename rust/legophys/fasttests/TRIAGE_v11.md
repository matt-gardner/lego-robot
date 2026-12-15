# Root-cause triage (v11, 0.6.7 native 3f3901f3)

Whole pile rebuilt cold from the end poses, plus a warm restore of the pile's own snapshot. Mover motion is measured in the SECOND second (after each engine's transient), on legophys (L = max(cold, warm)) and on Lego-scale Rapier: R = 8 substeps, RC = Coulomb, R1/RI = 1 substep.
R1/RI are uninformative: 1-substep Rapier is unstable on whole piles (pile-median motion several mm).

| class | count | meaning |
|---|---|---|
| NOREPRO | 19 | the end state does not move in legophys (the failure happened earlier in generation; needs a mid-settle snapshot) |
| PHYSICAL | 10 | Rapier also moves it about as much: a genuinely unstable configuration |
| SOLVER | 5 | legophys moves, Rapier (8 substeps) holds: a legophys solver/contact defect (substep vs contact-set needs A's contacts_sbs) |
| SOLVER/FRICTION | 1 | as SOLVER, and Rapier with Coulomb friction also moves: friction-model sensitive |

| pile | mover | final class | L cold | L warm | R | RC | R1 | RI |
|---|---|---|---|---|---|---|---|---|
| seed_00433/failed_attempt_s433_0001 | 3069bp0j | NOREPRO | 0.049 | 0.090 | 2.240 | 2.053 | 13.502 | 19.947 |
| seed_00414/failed_attempt_s414_0001 | 40940 | NOREPRO | 0.076 | 0.000 | 0.075 | 0.503 | 0.099 | 0.000 |
| seed_00410/failed_attempt_s410_0001 | 2408p04 | NOREPRO | 0.071 | 0.073 | 0.122 | 0.122 | 1.775 | 12.483 |
| seed_00411/pile_0001 | 3010 | NOREPRO | 0.001 | 0.067 | 0.159 | 0.162 | 5.980 | 5.025 |
| seed_00424/failed_attempt_s424_0001 | 4162p1l | NOREPRO | 0.048 | 0.063 | 0.019 | 0.028 | 1.687 | 0.887 |
| seed_00438/failed_attempt_s438_0001 | 3846p4y | NOREPRO | 0.031 | 0.061 | 0.106 | 0.177 | 2.751 | 4.655 |
| seed_00434/pile_0001 | 4162p19 | NOREPRO | 0.032 | 0.043 | 0.097 | 0.065 | 8.053 | 6.838 |
| seed_00404/failed_attempt_s404_0001 | 3068bpx9 | NOREPRO | 0.041 | 0.033 | 0.264 | 0.230 | 1.851 | 4.832 |
| seed_00427/failed_attempt_s427_0001 | u8029c01 | NOREPRO | 0.024 | 0.036 | 0.232 | 0.321 | 4.016 | 4.876 |
| seed_00430/failed_attempt_s430_0001 | 6112 | NOREPRO | 0.035 | 0.028 | 0.903 | 0.843 | 3.202 | 9.093 |
| seed_00403/pile_0001 | 3009pti | NOREPRO | 0.031 | 0.011 | 9.345 | 8.969 | 1.977 | 1.765 |
| seed_00406/failed_attempt_s406_0001 | 3068bp84 | NOREPRO | 0.015 | 0.030 | 0.128 | 0.297 | 2.187 | 1.995 |
| seed_00415/pile_0001 | 3010pzx | NOREPRO | 0.026 | 0.021 | 0.027 | 0.232 | 13.793 | 32.797 |
| seed_00417/pile_0001 | 3044a | NOREPRO | 0.004 | 0.026 | 0.052 | 0.058 | 2.640 | 5.537 |
| seed_00432/pile_0001 | 87079p0b | NOREPRO | 0.009 | 0.018 | 0.060 | 0.144 | 3.345 | 4.341 |
| seed_00409/failed_attempt_s409_0001 | 3008p24 | NOREPRO | 0.012 | 0.013 | 0.060 | 0.062 | 3.641 | 1.645 |
| seed_00419/failed_attempt_s419_0001 | 30321 | NOREPRO | 0.008 | 0.009 | 0.142 | 0.170 | 2.204 | 1.450 |
| seed_00412/failed_attempt_s412_0001 | 3005pf1 | NOREPRO | 0.000 | 0.000 | 0.086 | 0.089 | 3.827 | 4.865 |
| seed_00428/pile_0001 | 3846p40 | NOREPRO | 0.000 | 0.000 | 0.023 | 0.013 | 1.971 | 1.971 |
| seed_00420/failed_attempt_s420_0001 | 3001pt2 | PHYSICAL | 0.736 | 0.402 | 0.466 | 1.473 | 1.501 | 11.986 |
| seed_00400/failed_attempt_s400_0001 | 3008p0c | PHYSICAL | 0.583 | 0.466 | 1.097 | 3.197 | 7.406 | 11.727 |
| seed_00431/failed_attempt_s431_0001 | 3068bpg7 | PHYSICAL | 0.216 | 0.459 | 0.696 | 0.453 | 1.933 | 5.333 |
| seed_00436/failed_attempt_s436_0001 | 43723a | PHYSICAL | 0.189 | 0.379 | 0.360 | 1.030 | 5.076 | 1.183 |
| seed_00437/failed_attempt_s437_0001 | 3622p01 | PHYSICAL | 0.283 | 0.034 | 0.270 | 0.219 | 4.103 | 5.531 |
| seed_00429/failed_attempt_s429_0001 | 3005pv0 | PHYSICAL | 0.148 | 0.158 | 0.874 | 1.804 | 33.728 | 23.129 |
| seed_00418/failed_attempt_s418_0001 | 3009ptl | PHYSICAL | 0.108 | 0.141 | 1.933 | 1.705 | 10.418 | 10.831 |
| seed_00408/failed_attempt_s408_0001 | 3005pf2 | PHYSICAL | 0.135 | 0.035 | 0.540 | 0.419 | 0.299 | 0.560 |
| seed_00435/failed_attempt_s435_0001 | 87994 | PHYSICAL | 0.126 | 0.110 | 1.515 | 2.389 | 7.820 | 20.330 |
| seed_00439/failed_attempt_s439_0001 | 3070bptp | PHYSICAL | 0.111 | 0.111 | 0.174 | 0.240 | 3.871 | 4.907 |
| seed_00423/failed_attempt_s423_0001 | 6636p06 | SOLVER | 6.255 | 11.424 | 0.203 | 0.194 | 3.293 | 5.680 |
| seed_00402/pile_0001 | 87079px9 | SOLVER | 0.255 | 0.475 | 0.064 | 0.108 | 15.373 | 2.533 |
| seed_00405/failed_attempt_s405_0001 | 60601p01 | SOLVER | 0.204 | 0.224 | 0.011 | 0.007 | 9.809 | 7.141 |
| seed_00416/failed_attempt_s416_0001 | 4345a | SOLVER | 0.149 | 0.188 | 0.067 | 0.082 | 7.639 | 7.413 |
| seed_00401/failed_attempt_s401_0001 | 3846 | SOLVER | 0.178 | 0.160 | 0.064 | 0.075 | 0.501 | 1.920 |
| seed_00426/failed_attempt_s426_0001 | 3068bp0k | SOLVER/FRICTION | 0.246 | 0.288 | 0.035 | 1.558 | 1.493 | 1.585 |

## Pass 3: mid-settle (tick 12000, warm restore of the data helper's same-build snapshots, 0.6.7)

Worst mover in the 2nd second of a 2 s continuation; Rapier (Lego scale) runs the whole pile from the same poses and velocities.

| class | count |
|---|---|
| PHYSICAL | 12 |
| SOLVER | 7 |
| SETTLED | 7 |
| SOLVER_FRICTION | 1 |

| seed | mover | class | L | R | RC | L median | R median |
|---|---|---|---|---|---|---|---|
| seed_00400 | 3846p4g | PHYSICAL | 10.410 | 11.016 | 11.918 | 0.085 | 0.187 |
| seed_00424 | 3070bptr | PHYSICAL | 1.876 | 1.689 | 10.107 | 0.043 | 0.199 |
| seed_00435 | 2431pzc | PHYSICAL | 1.679 | 1.190 | 0.406 | 0.060 | 0.157 |
| seed_00431 | 3068bph1 | PHYSICAL | 0.747 | 0.638 | 0.293 | 0.031 | 0.068 |
| seed_00433 | 3010p14 | PHYSICAL | 0.539 | 0.280 | 0.444 | 0.040 | 0.341 |
| seed_00414 | 49311ps0 | PHYSICAL | 0.357 | 5.652 | 1.735 | 0.055 | 0.117 |
| seed_00420 | 87079px8 | PHYSICAL | 0.233 | 0.921 | 0.741 | 0.067 | 0.873 |
| seed_00406 | 14395 | PHYSICAL | 0.199 | 0.269 | 0.478 | 0.016 | 0.059 |
| seed_00423 | 3069bpf2 | PHYSICAL | 0.192 | 0.183 | 0.140 | 0.014 | 0.063 |
| seed_00404 | 35480 | PHYSICAL | 0.163 | 0.566 | 0.546 | 0.003 | 0.055 |
| seed_00429 | 6213p02 | PHYSICAL | 0.144 | 2.706 | 1.343 | 0.045 | 1.195 |
| seed_00438 | 3846p4e | PHYSICAL | 0.136 | 1.090 | 0.715 | 0.007 | 0.079 |
| seed_00408 | 3005pf2 | SETTLED | 0.097 | 0.390 | 0.571 | 0.009 | 0.017 |
| seed_00432 | 87079p0b | SETTLED | 0.094 | 0.129 | 0.382 | 0.001 | 0.211 |
| seed_00410 | 5850 | SETTLED | 0.092 | 0.061 | 0.015 | 0.017 | 0.030 |
| seed_00402 | 6178p02 | SETTLED | 0.056 | 0.711 | 1.087 | 0.003 | 0.061 |
| seed_00409 | 51739 | SETTLED | 0.047 | 0.003 | 0.017 | 0.002 | 0.011 |
| seed_00434 | 3004pz8 | SETTLED | 0.025 | 0.565 | 0.782 | 0.002 | 0.053 |
| seed_00412 | 2431pk1 | SETTLED | 0.025 | 0.076 | 0.150 | 0.002 | 0.029 |
| seed_00419 | 4162p0a | SOLVER | 4.008 | 0.055 | 0.105 | 0.275 | 0.214 |
| seed_00401 | 24299p01 | SOLVER | 3.853 | 0.355 | 0.215 | 0.028 | 0.081 |
| seed_00430 | u8003d | SOLVER | 0.878 | 0.061 | 0.050 | 0.098 | 0.056 |
| seed_00426 | 3004p12 | SOLVER | 0.852 | 0.029 | 0.051 | 0.048 | 0.170 |
| seed_00405 | 3010pzl | SOLVER | 0.234 | 0.005 | 0.022 | 0.010 | 0.006 |
| seed_00416 | 6636p08 | SOLVER | 0.114 | 0.076 | 0.081 | 0.011 | 0.031 |
| seed_00418 | 825ap06 | SOLVER | 0.109 | 0.078 | 0.078 | 0.006 | 0.074 |
| seed_00427 | 3070bpf3 | SOLVER_FRICTION | 1.848 | 0.265 | 1.362 | 0.960 | 0.118 |

### Pass 3 addendum: gatewindow seeds 436/437/439 (tick 12000, warm, 0.6.7)

| seed | mover | class | L | R | RC |
|---|---|---|---|---|---|
| seed_00436 | 43723a | PHYSICAL | 0.260 | 2.087 | 0.740 |
| seed_00437 | 24307p01 | PHYSICAL | 0.116 | 1.181 | 1.365 |
| seed_00439 | 3009pk2 | PHYSICAL | 0.231 | 1.125 | 0.731 |

Pass 3 totals including the addendum (30 piles): PHYSICAL 15, SOLVER 7, SOLVER_FRICTION 1, SETTLED 7.

## Static-equilibrium LP on the PHYSICAL movers (`static_lp_multi.py`)

This is a second oracle, because Rapier is soft and can creep. It extends A's `static_lp.py` to a neighbourhood of free bodies:
- **Free set:** the mover plus every body within DEPTH contact hops. DEPTH 1 and 2 were both run.
- **Fixed:** the outer ring and the table.
- **Contact rows:** every solver-eligible row (`cached_pile_contact_geometry`) after restoring the snapshot on its own build (0.6.7) and stepping 1 tick.
- **Friction:** μ = max of the two catalog frictions; the table uses μ = 1. The cone is an inner 16-facet polygon.
- **Search:** bisection on the uniform cone fraction s.

Rule: if s_min < 0.9, the case moves to SOLVER; otherwise it stays PHYSICAL. Snapshots:
- Pass 2: the end `world.snapshot`.
- Pass 3: `tick12000.snapshot`.

Raw rows: `staticlp_v11.jsonl` (d1, d2 and controls).

| case | mover | s_min d1 | s_min d2 (free bodies) | verdict (d2) |
|---|---|---|---|---|
| p2 s437 | 3622p01 | 0.12 | 0.73 (16) | SOLVER |
| p2 s418 | 3009ptl | 0.59 | 0.71 (8) | SOLVER |
| p2 s420 | 3001pt2 | 0.58 | timeout | unresolved (SOLVER at d1) |
| p2 s408 | 3005pf2 | infeasible | infeasible, even at μ×50 | PHYSICAL |
| p2 s400 | 3008p0c | infeasible | infeasible, even at μ×50 | PHYSICAL |
| p2 s431 | 3068bpg7 | 0.15 | 0.78 (14) | SOLVER |
| p2 s436 | 43723a | 0.78 | 0.78 (12) | SOLVER |
| p2 s439 | 3070bptp | 0.38 | 0.56 (18) | SOLVER |
| p2 s429 | 3005pv0 | 0.20 | 0.69 (25) | SOLVER |
| p2 s435 | 87994 | infeasible | infeasible (feasible at μ×50) | PHYSICAL |
| p3 s400 | 3846p4g | 0.46 | infeasible | PHYSICAL |
| p3 s414 | 49311ps0 | 0.60 | 0.74 (37) | SOLVER |
| p3 s431 | 3068bph1 | 0.76 | 0.95 (36) | PHYSICAL |
| p3 s404 | 35480 | 0.65 | 0.82 (23) | SOLVER |
| p3 s433 | 3010p14 | 0.27 | 0.27 (9) | SOLVER |
| p3 s420 | 87079px8 | 0.29 | 0.61 (24) | SOLVER |
| p3 s406 | 14395 | 0.52 | 0.69 (33) | SOLVER |
| p3 s423 | 3069bpf2 | 0.82 | 0.84 (19) | SOLVER |
| p3 s435 | 2431pzc | infeasible | infeasible (feasible at μ×50) | PHYSICAL |
| p3 s424 | 3070bptr | infeasible | infeasible, even at μ×50 | PHYSICAL |
| p3 s438 | 3846p4e | 0.61 | 0.65 (8) | SOLVER |
| p3 s429 | 6213p02 | 0.44 | 0.76 (24) | SOLVER |
| p3 s436 | 43723a | infeasible | infeasible (feasible at μ×50) | PHYSICAL |
| p3 s437 | 24307p01 | 0.86 | 0.86 (16) | SOLVER |
| p3 s439 | 3009pk2 | 0.68 | 0.68 (28) | SOLVER |

**Reclassification at depth 2** (the more conservative setting; s_min rises as the free set grows):
- **Pass 2 (10 cases):** 6 move to SOLVER, 3 stay PHYSICAL, and s420 is unresolved because the solve timed out (d1 0.58).
- **Pass 3 (15 cases):** 10 move to SOLVER and 5 stay PHYSICAL.
- **Revised Pass 3 totals:** SOLVER 17, SOLVER_FRICTION 1, PHYSICAL 5, SETTLED 7.

**Caveats:**
- **Rigid-body LP.** The LP is statically indeterminate: any force split that balances the loads is allowed, and deformation compatibility is not imposed. Feasibility shows that a static solution *exists*. It does not show that a solver will reach that solution from the current velocities.
- **Fixed ring.** The fixed outer ring can supply any reaction force. That is why s_min rises from d1 to d2, and some cases may cross 0.9 at d3.
- **Controls barely separate.** Controls were run on 40 non-PHYSICAL movers: NOREPRO, SUBSTEP, SOLVER and SETTLED. Nearly all are feasible, with s 0.0–0.81, the same range as the PHYSICAL cases. So the LP rules cases *in* (an equilibrium exists). It does not rank how unstable a case is.
- **Infeasibility is weaker evidence than feasibility.** One SETTLED control (p3 s408) is infeasible even at μ×50, which means its row set is missing a support. Treat the "infeasible, even at μ×50" verdicts (p2 s408, p2 s400, p3 s424) as missing contact rows at the snapshot, not as proven instability.
