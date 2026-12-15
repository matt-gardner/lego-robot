# Rapier oracle scale check

Through `fasttests` 300bb64, the oracle used Rapier's default contact softness: 30 Hz natural frequency, with length_unit 0.01 (10 µm allowed error). That is metre-scale softness.
- 16 mm boxes sank 1.1 mm (bottom of a 3-stack) to 3.4 mm (top).
- A 10-box stack sank 83 mm, i.e. it collapsed.
- Rapier therefore accepted contact slack that legophys correctly treats as tight.

The new default is Lego scale: length_unit 0.001 (1 µm allowed error), contact_natural_frequency 700 Hz, 8 solver iterations, dt 2 ms. Spec keys `length_unit`, `contact_hz` and `allowed_linear_error` override it.

Sweep (stack sink at rest; drift between 1 and 5 s):

| config | 3-stack sink | 10-stack sink | 10-stack drift |
|---|---|---|---|
| old 30 Hz, lu 0.01 | 3.39 mm | 83.4 mm (collapse) | — |
| 300 Hz | 0.037 | 86 (collapse) | — |
| 500 Hz | 0.015 | 0.11–0.15 | 0 |
| **700 Hz, 8 iterations (default)** | **0.009** | **0.062** | **0** |
| 1000 Hz, 4 iterations | 0.010 | 0.48 | 0.36, jitters |

Analytic slides at Lego scale: 30° and 35° both match g(sinθ−μcosθ) to 0.00%.

## Rapier-confirmed scenes re-run (target displacement in 2 s; limit 1 mm)

| scene | legophys 0.6.6 | Rapier old | Rapier Lego scale | verdict |
|---|---|---|---|---|
| s203_wedge_partner_dynamic | 10.35 | 0.33 | 0.006 | holds (stronger) |
| ↳ Rapier with legophys ingredients | — | 10.27 | 10.12 | reproduces the failure |
| m1_ladder_088cone (5 s) | 5e-9 | 0.004 | 3e-11 | holds |
| m1_ladder_060cone (5 s) | 6e-11 | 0.007 | 2e-10 | holds |
| m1_ladder_infeasible (1 s, must move) | 0.209 | 0.50 | 0.212 | moves, as required |
| pile_s25_b75 | 1.6e4 | 0.44 | 0.020 | holds |
| pile_s14_b20 | 92 | 0.18 | **0.82** | holds only marginally (<1 mm) |
| pile_s49_b56 | 1.7e4 | 0.22 | 0.025 | holds |
| pile_s52_b39 | 4.6 | 0.43 | 0.016 | holds |
| pile_s54_b18 | 2.8 | 0.26 | 0.035 | holds |
| pile_s65_b69 | 2.4e13 | 0.38 | 0.25 | holds |
| pile_s210_b58 | 1.31 | 0.28 | 0.003 | holds |
| pile_s214_b60 | 1.3e4 | 0.08 | 0.008 | holds |

- Every previous "Rapier holds it" verdict survives at Lego scale, mostly by 10–100×.
- s14 is the weakest: 0.82 mm. Treat it as provisional.
- A whole cold pile (s203 tick 14000, 88 bodies) in Rapier:
  - old config: median 5.5 mm in 0.5 s, 72 bodies above 1 mm (slumping);
  - Lego scale: median 0.18 mm, 2 bodies above 1 mm.
- Earlier harvest statistics that counted "Rapier-only moves" were inflated by the soft oracle. Harvests are now re-run at Lego scale.
- Harvested scenes now run Rapier live, not from a stored value.
