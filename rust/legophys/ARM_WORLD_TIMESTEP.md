# Arm world time step and ledger cost (data collection)

**Decision (coordinator, 2026-12-17):** data collection uses the unified arm world (production substepped pile solve
with the arm rows, `arm-pile-unify`) at **dt = 2 ms**, with **impulse-ledger capture OFF**.

## Why 2 ms: energy accounting is dt-clean; peak speeds are chaotic, not dt-converging

dtconv4: 20 mm/s cruise sweep through a ~120-part pile (`fasttests/arm_pile_cost.py --sweep-s 4`,
`ENERGY=5.0,20`), exact work-energy over the window from the substep-resolved ledger
(`fasttests/work_energy_window.py`). Results: `outputs/physics-a-wheels/arm-pile-unify/dtconv4/u615_dt*.json`.

| dt | dE uJ | W_arm uJ | W_static uJ | part-part net uJ | E_rest_gravity_kick uJ | row closure max uJ | peak part speed m/s |
|---|---|---|---|---|---|---|---|
| 2 ms | -646 | 67,647 | -68,614 | -24,810 | 25,118 | 0.018 | 0.253 |
| 1 ms | 317 | 92,470 | -78,176 | -26,549 | 12,559 | 0.029 | 0.539 |
| 0.5 ms | 98 | 87,886 | -67,945 | -26,125 | 6,279 | 0.022 | 0.357 |
| 0.25 ms | -867 | 103,845 | -75,397 | -32,494 | 3,140 | 0.0037 | 0.313 |
| 0.125 ms | -823 | 57,129 | -39,958 | -19,564 | 1,570 | 0.0028 | 0.482 |

* At every dt the system is net dissipative (excess <= -57,952 uJ). The table never does positive work on any part,
  part-part contacts are net dissipative, and every part's velocity change is explained by its rows within 0.03 uJ.
* `E_rest_gravity_kick` (resting parts' per-substep gravity kick, ~N m g^2 h^2 / 2) halves exactly with dt: integrator
  bookkeeping, not a pump.
* Peak part speed and arm work do not trend with dt. The pile response depends on the contact ordering, so a single
  trajectory's peak speed is not a dt-convergence observable. Use the energy accounting.
* Single-part energy bounds (KE vs own COM drop) can exceed 1. They ignore arm work fed through neighbours; the exact
  ledger shows no energy creation.

## Ledger capture cost: keep it off for collection

Same 2 ms sweep, same wheel (`/tmp/lsub2-pkg`, ledger-substep 1ef2ae0), host load ~35-40:

| ledger | CPU ms/tick | trajectory |
|---|---|---|
| on (substep detail + per-tick work-energy evaluation in Python) | 298 | reference |
| off | 38.0 | identical (same peak speed 0.2533 m/s, body 90, t 10.264 s) |

Capture plus its Python consumer is ~87% of the cost; physics is unchanged (the ledger is observational). Since
ledger-substep 8968b8c the default capture is the per-tick aggregate and substep detail is opt-in
(`configure_impulse_ledger(True, substeps=True)`), but collection should not enable capture at all.

The remaining 38 ms/tick is the contact-rich sweep: the arm ploughs through the pile, ~120 parts. A pile pick touches
far fewer parts; perf measures ~17 ms/tick there.
