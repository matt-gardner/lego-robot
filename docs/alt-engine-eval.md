# Drake on the 100-brick solid replay

Keep MuJoCo. This Drake configuration reproduced exactly locally but did
not improve creep, hold throughput or sampled overlap.

| Engine | Hold wall s | realtime | p50 / p90 / max mm | >0.1 / >1 mm | peak penetration mm |
|---|---:|---:|---:|---:|---:|
| [MuJoCo solid](physics-benchmark-v1.md) | 523.46 | 0.0191x | 0.102 / 1.256 / 2.498 | 50 / 15 | 0.624 |
| Drake 1.58.0 | 659.69 / 661.17 | 0.0151x | 0.535 / 1.555 / 3.453 | 91 / 24 | 2.538 |

From repo root with the generated `outputs/solid_brick_v1/after-100` assets:

```sh
uv run --no-project --python 3.12 --with drake==1.58.0 python experiments/alt_engine/replay.py
```

Two concurrent Mac arm64 processes; timings include hold queries, not build.
Each used all 61 XML convex vertex sets per brick, compliant hydroelastic
10 MPa, rigid plane, default contact fallback, 2 ms steps. Replayed drops.json
poses and times with zero initial velocity, then waited 1.1 s (fixed, not
MuJoCo's admission test). Drop through wait took 175.84 / 176.17 s.
Different trajectories can cause spawn overlaps. Compare workloads, not
identical settled states or isolated CPU speeds. Every 50 ms for 10 s record
maximum per-origin excursion and SceneGraph point-pair depth (geometric
overlap, not pressure). Both final plant q/v SHA256:
`dcaa6ee7eb35c646ebcb5e0d5e1f9a4b7cd85463f53403e68f8e5ef36f2fac45`.

Both failed the same idealized pick: reset opposing pads each step around
highest origin object_00097, close across local Y to 15.8 mm over 100 ms,
then lift vertically 60 mm in 600 ms. Brick rose 0.159 mm; final translation
error 59.879 mm. No approach or arm controller; this tests one pinch only.

Port cost: high for arm (parse URDF, weld base, reconcile joint axes,
actuators, limits, filters and pad materials); moderate for checkpoints
(clone diagram context locally, persist time, state, inputs and controller
state for restart and verify continuation); moderate for admission (map
geometry IDs to parts and combine depth queries with hydroelastic surface
results instead of counting point contacts). Bullet CPU is a candidate
for compound hulls; verify small-scale margins first. Genesis would need
Mac backend and compound import validation; no native PhysX Python path
verified here. None of those three were timed.
