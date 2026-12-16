# s14_squeeze_launch_early: ring_hull bisect + mechanism (DIAG ONLY, not for merge)

Scene: main 86ce78a fasttests `s14_squeeze_launch_early` (states/s14_early_launch.json), gate 1 m/s.

## Bisect (git bisect run, legophys-v0.6.9..af166cc, path rust/legophys/src)
| commit | max speed m/s |
|---|---|
| eb43428 | 0.0038 PASS |
| 267dafb | 0.099 PASS |
| 649fed8 (parent) | 0.135 PASS |
| **b72bea2 ring_hull** | **3.84 FAIL (first bad)** |
| fa57ae1 | 3.12 FAIL |
| af166cc | 4.04 FAIL |
`LEGOPHYS_NO_RING_HULL=1` on af166cc or on the b72bea2 wheel: 0.135 PASS.
Script: outputs/physics-stress-robust/s14-bisect/bis.sh, results in bisect.txt.

## Mechanism (this branch's diag switches)
- `LEGOPHYS_DIAG_RING_HULL_LOG=1`: about 285 ring_hull witnesses per tick, all with end-on cos 1.000000,
  faces 16 (n=-z) and 20 (n=+z), gaps -0.05..+0.06 mm over ticks 1-22 (-1.09 mm only at tick 34, after
  the launch has started). Feet inside the face polygon. Geometrically correct: tube ends pressing 0904
  from both sides of the env slot.
- Row count on pair (env, 0904): about 530 per tick with ring_hull vs about 280 without, so the slot is far more
  over-constrained.
- Global warm start off (`LEGOPHYS_DIAG_NO_WARM`, branch s14-diag 945e2dd): 0.0048 m/s PASS.
- Tube/refined rows only started cold (`LEGOPHYS_DIAG_TUBE_COLD=1`, this branch): 2020 m/s (worse).
- Unique feature ids for refined rows (stop parry match_contacts copying one impulse onto all UNKNOWN-fid
  rows), tried and rejected: 28.7 m/s (worse).
- B's LEGOPHYS_UNIFIED_ROW (helper/physics-b/conv 5327c24): 0.84 m/s PASS (B's measurement).

Conclusion (agreed with the coordinator): ring_hull rows are correct support. They expose the PGS warm-start
amplification on an over-constrained slot. The fix belongs in the solver's warm start (B), gated by
s14_squeeze_launch_early.
