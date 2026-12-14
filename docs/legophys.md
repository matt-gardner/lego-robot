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

## Decision: replace the contact solver

Append `-- --awake` to disable sleep, `-- --stiff` for 120 Hz contacts
and normalized allowed error 0.0001, or combine both flags.

| Run | Sleeping body samples / 20100 | Hold wall s | Max drift mm | Above 0.1 mm | Depth mm |
|---|---:|---:|---:|---:|---:|
| repeat | 19826 | 0.217 | 0.066 | 0 | 1.251 |
| awake | 0 | 15.849 | 9.845 | 63 | 1.255 |
| stiff | 7633 | 8.259 | 3.276 | 69 | 0.269 |
| stiff awake | 0 | 13.921 | 4.260 | 74 | 0.269 |

The apparent success depends on sleep. Stiffer contacts alone reduce
overlap but do not resolve sliding. Retain Parry geometry and replace
the dynamics with persistent, warm-started unilateral constraints and
disk-projected Coulomb friction. Keep geometric depenetration separate
from physical velocity so overlap correction cannot inject momentum.

## Custom awake replay

Append `-- --custom` to the original command. Two independent runs gave
the same sampled translation p50/90/95/max in mm:
1.25e-10 / 9.29e-10 / 1.10e-9 / 9.27e-9. No pieces exceeded 0.1 mm.
Peak sampled manifold depth was 0.005 mm. These are numerical excursions,
not physical accuracy claims: collision geometry uses f32, dynamics f64.
Drop + settle took 5.587 / 6.001 s for 5.4 s simulated; hold took
8.405 / 8.491 s for 10 s simulated. Overall and settled throughput exceed
realtime on this fixture; the active phase alone does not.

Parry tracks compound manifolds and carries world-space contact impulses
between steps. The solver applies gravity to every brick every step, then
projects normal and tangential impulses for up to 24 sweeps, stopping at
1e-6 maximum impulse change. No body sleeps. The deepest overlap per pair
above 0.005 mm drives a separate translation-only projection, not a velocity
bias. This approximation does not account for angular position corrections.
The replay uses discrete collision detection, not continuous sweep tests.

## Falsification checks

`cargo test --release --lib -- --nocapture` in the crate uses a 32 x 16 x
10 mm box and the same stepping code. At unit friction, tilting gravity
40/50 degrees produced 0.000000073/24.425 mm displacement in 200 ms.
Moving the COM from 4 mm inside to 4 mm outside the table edge changed
rotation after 80 ms from 1.1e-10 to 1.066 radians. Dropping from 50 mm
COM height gave peak post-step mechanical energy 0.999608 times initial
and final height 4.995 mm. This bounds peak energy, not monotonicity.

`-- --custom --verify` runs two complete 100-brick replays with a
50 ms push toward negative X on the rightmost brick at hold start.
The force is 20 N/kg times brick mass (20,000 mm/s²). Body 54 moved
3.898 mm; three others exceeded 0.1 mm. Maximum endpoint displacement
over the last second was zero. Pose and velocity bits matched across
both runs at every step on the same machine and build.

## SO-101 reduced grasp fixture

Append `-- --grasp /path/to/robot-model/so101.xml`. The six hinge transforms
and limits come from the canonical MJCF. The moving jaw origin is checked
against MuJoCo at `[0.2,-0.3,0.4,-0.5,0.6,0.1]`. This model uses the actual
hinged jaw, not parallel translation. It drives independent armatures with
the STS3215 position gains, damping and torque limit; only the jaw hinge
receives contact feedback. Upstream links are prescribed to the contact
solver. This is not full coupled multibody dynamics or self-collision.

Starting around a supported brick, close then raise the shoulder and hold
for 10 seconds. Only `fixed_jaw_box4` and `moving_jaw_box2` contact the
61-hull brick. At friction 1 the lift was 35.083 mm, maximum gripper-relative
translation 0.00575 mm during lift and hold, peak overlap 0.148 mm.
At zero jaw friction the lift was 0.005 mm. No attachment constraint.
