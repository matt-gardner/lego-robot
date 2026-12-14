# Rapier pile baseline

Run from `outputs/solid_brick_v1/after-100`:

```
cargo run --locked -j4 --release --manifest-path ../../../rust/legophys/Cargo.toml
```

Rapier 0.22 provides compound hulls, sleeping islands, joint motors and
optional serialization without Avian's ECS dependency or Jolt's native
bridge. The replay speed justifies testing it before writing a solver.
Neither alternative was timed.

On the Mac, replaying drops.json with 61 hulls per brick at 2 ms in mm
units took 6.042 s for 5.4 simulated seconds including three seconds after
the last spawn (0.89x). A subsequent ten seconds took 0.211 s. Maximum
excursions sampled every 50 ms had nearest-rank p50/90/95/max of
0.00361/0.00784/0.01179/0.06632 mm. No piece exceeded 0.1 mm.
Peak sampled manifold penetration was **1.251 mm**; sleeping can preserve
bad overlaps. This is not admission quality. Timing excludes setup.

This fixture-specific reader assumes identity mesh transforms, equal unit
masses with hull-derived inertia and a finite tabletop. It replays fixed
placements, not adaptive clearance checks. It is not a general MJCF loader.
