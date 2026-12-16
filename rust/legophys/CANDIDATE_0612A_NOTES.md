# legophys 0.6.12 candidate A (helper/physics-a/candidate-0.6.12-a)

Linear stack on main d0a8bd3 (0.6.11 + suite). Wheels per layer:
outputs/physics-a-wheels/cand-0612a/<layer>/ (layers.txt lists commit and native sha).

| layer | content |
|---|---|
| L1 | T1 swept table prediction + P1 cylinder-cuboid phantom repair (stress-robust 6c384b6, 5266953) |
| L2 | validity: tube::invalid_manifold also judges box/hull leaves against the exact f64 SAT depth (cold_static); one repair for cold query, pile refresh and arm pair cache; off LEGOPHYS_NO_CYL_BOX_REPAIR=1 / LEGOPHYS_NO_INVALID_MANIFOLD_REPAIR=1 |
| L3 | World.add_static_box (statics as a snapshot trailer) |
| L4 | robot-file loader, native arm FK/IK (perf 4ac4e68, 4fd098e) |
| L5 | servo-main; implicit MuJoCo position-actuator servo is the DEFAULT; old path LEGOPHYS_SERVO_EXPLICIT=1 (or LEGOPHYS_SERVO_IMPLICIT=0); snapshots format 7 with an arm |
| L6 | arm-unified band law (no 5 um speculative cliff on arm rows); off LEGOPHYS_ARM_SPECULATIVE_CLIFF=1 |
| L7 | (pending) stress-robust L1 lost-brick 9c69652, inserted when its suite is clean |
| L8 | perf row-skip (exact no-op PGS row skip; LEGOPHYS_NO_ROW_SKIP=1) + profile/k*n parents |
| L9 | perf env-flag caching, fixed-body apply skip, const-size dry-friction LU (bit-identical) |
| top | version 0.6.12; accept_068 keys the robot-only 8+8 golden by version and servo mode |

## Goldens
- robot-only 8+8: `physics-reference-suite-v1/arm-catalog-append-001/before-0.6.12-servo-implicit/robot-only.jsonl`
  (PROVENANCE.json beside it). With LEGOPHYS_SERVO_EXPLICIT=1 the candidate reproduces the 0.6.11 golden
  byte-for-byte; the old golden is kept and still gates explicit runs.
- N6 52-fixture: unchanged.

## Known FAIL (accepted by the coordinator, not gating)
- `stack_place_3003_on_3003_press` (legophys-only, limit 0.1 mm): 0.085 (L5) -> 0.193 mm (L6).
  Cause: a real pile engine defect - under a heavy (~50 N) arm press the support's table rows are lost
  for ~3 ticks (it sinks ~15 um, rebounds +4 um above rest, table impulse exactly 0) and the dragged top
  carries it ~0.1 mm (trace: grasp/oracle/stack_trace.py). arm-unified exposes it by transmitting the
  real servo force (correct behaviour). Owner: B (block normal solve work).
