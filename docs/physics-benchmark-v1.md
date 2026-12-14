# Saved-pile physics benchmark v1

Measured on the native Mac host, MuJoCo 3.17.0, using complete saved integration
states and saved actuator controls. No policy, rendering, hardware, or training.
All holds last 10 simulated seconds. Original pile and catalog files are unchanged.
Raw per-piece drift and kinetic-energy/contact traces are in
`outputs/physics_benchmark_v1/*.json`. Generated binary variants are deliberately
not committed and can be rebuilt with the commands below.

## Results

Translation and rotation are maximum sampled excursions from the initial pose,
not only final-minus-initial displacement. Penetration is maximum sampled contact
penetration. Sampling is every 0.1 simulated seconds; narrow spikes may be missed.

| Saved pile / variant | Wall s | Sim s/wall s | Max translation mm | Max rotation degrees | Penetration mm |
|---|---:|---:|---:|---:|---:|
| 0001, 20 pieces, baseline | 9.61 | 1.0403 | 0.003 | 0.013 | 0.003 |
| 0003, 40 pieces, baseline | 8.50 | 1.1766 | 0.032 | 0.146 | 0.024 |
| 0104, 80 pieces, baseline first run | 414.11 | 0.0241 | 9.199 | 69.433 | 0.774 |
| 0104, baseline repeat | 168.16 | 0.0595 | 9.199 | 69.433 | 0.774 |
| 0104, elliptic + impratio 10 | 218.72 | 0.0457 | 3.361 | 40.664 | 0.778 |
| 0104, noslip 10 (unchanged control) | 221.64 | 0.0451 | 9.199 | 69.433 | 0.774 |
| 0104, geom solref 2 ms | 161.92 | 0.0618 | 10.537 | 93.094 | 0.788 |
| 0104, native sleeping | 63.42 | 0.1577 | 7.473 | 56.806 | 0.772 |
| 0104, pyramidal cone | 292.74 | 0.0342 | 11.107 | 100.132 | 0.778 |
| 0104, noslip disabled | 81.80 | 0.1222 | 6.676 | 45.401 | 0.830 |
| 0104, half timestep | 323.75 | 0.0309 | 3.280 | 40.789 | 0.770 |
| 0104, convex coplanar shell merge | 64.35 | 0.1554 | 8.058 | 50.083 | 1.566 |

Baseline 0104 is already elliptic, implicitfast, noslip 10, timestep 1 ms,
impratio 1. The `elliptic` benchmark profile therefore changes only impratio for
this pile. The historical `stiff-contact` result filename means setting **geom**
solref to `[.002, 1]`, leaving explicit table-pair solref unchanged. This is not
uniformly stiffer: existing geom time constants range from 1 to 20 ms. The CLI
now names this experiment `geom-solref-2ms`.

Timing has substantial host-contention variation: unchanged controls reproduce
drift exactly but not wall time. Compare speed estimates cautiously. Against the
repeat baseline, planar merging is about 2.61x faster and native sleeping 2.65x
faster; neither is a stability solution.

For baseline 0104, of 80 pieces, **29 move >0.1 mm, 7 >1 mm, 1 >5 mm**.
Largest: object_00066 9.199 mm/69.43 degrees; object_00018
3.360 mm/40.87 degrees; object_00051 2.728 mm/12.69 degrees.
This is a long tail, not uniform bulk translation. Total kinetic energy starts
at 1.72e-8 J and ends at 5.46e-9 J: a small kinetic-energy threshold alone would
misclassify this creeping scene.

Planar merging reduces piece shells 10,292 -> 4,698, total collision geoms
10,326 -> 4,732. It reuses the existing exact convex, hole-free coplanar merge,
preserves shell thickness and the geometric union, and remaps explicit table
contact pairs. Convexification of an entire part is never used. Removing internal
triangle edges changes contact manifolds even with the same geometric union;
the measured penetration regression is a reason not to promote it.

### Contact mechanism on the three worst pieces

A separate baseline replay samples matched geom-pair normals every 10 ms,
orienting each normal consistently from the focal piece toward the other geom.
World and body-local comparisons separate whole-piece rotation from contact-frame
changes. A flip means successive observed normals have a negative dot product;
gaps longer than 21 ms are excluded. This does not resolve sub-10-ms flips.

| Piece | Distinct geom pairs | Peak depth micrometres | World flips | Body-local flips |
|---|---:|---:|---:|---:|
| object_00066 | 58 | 653.0 | 37 | 43 |
| object_00018 | 62 | 75.4 | 4 | 8 |
| object_00051 | 87 | 75.4 | 4 | 9 |

The full shell thickness is 40 micrometres. Piece 66 penetrates up to 16.3 times
that thickness, with a minimum successive world-normal dot of -0.999973.
Its `collision_30` against piece 11's `collision_49` reaches 653 micrometres;
against `collision_50` it reaches 498 micrometres and has a normal flip.
Piece 18's `collision_181` against piece 51's `collision_114` reaches
75.4 micrometres but that particular deepest pair has stable normals.

Thus the proposed falsifier (stable normals and depths below shell thickness)
does not hold. Thin-shell side changes are a plausible mechanism, but this is
correlation: contact forces and a controlled thicker-shell intervention are
needed before claiming a force-bearing ratchet causes the drift. Not all deep
contacts flip, and flips of unloaded contacts may be harmless. Raw matched-pair
records are in `pile_0104-contacts.json`.

### Force-qualified and thickness follow-up

`pile_0104-contacts-forces.json` adds normal forces. A loaded flip requires
**both** adjacent samples to carry more than 1 mN, not only the new normal's
endpoint. Piece 66 has 30 loaded world-normal flips (maximum endpoint-minimum
force 20.2 mN); pieces 18 and 51 each have 4 (2.72 mN). Thus the observed flips
are not all unloaded contact noise. High-rate sampling detects a slightly larger
baseline excursion (9.211 mm rather than 9.199 mm).

The following controlled interventions retain the original prism count, mass,
inertia, friction, timestep and controls. Half-thickness increases from 20 to
100 micrometres; the full shell becomes 0.2 mm. This expands each surface by
80 micrometres and reduces cavity clearance by 160 micrometres. Starting from
the same saved poses introduces initial overlap; these are not fresh drops.

| Intervention | Max pile drift mm | Piece 66 / 18 / 51 drift mm | Loaded flips 66 / 18 / 51 | Sim s/wall s |
|---|---:|---|---|---:|
| Original direct replay | 9.211 | 9.211 / 3.363 / 2.728 | 30 / 4 / 4 | 0.0565 |
| Reconstructed 20-micrometre control, three pieces | 8.196 | 8.196 / 3.275 / 2.251 | 35 / 3 / 3 | 0.0569 |
| 100-micrometre shells, three pieces | 3.384 | 1.848 / 3.384 / 2.679 | 3 / 0 / 0 | 0.0559 |
| 100-micrometre shells, all pieces | 3.637 | 1.881 / 3.444 / 3.637 | 0 / 0 / 0 | 0.0546 |
| Firm contact, original geometry | 10.806 | 4.199 / 2.372 / 3.624 | 1 / 0 / 0 | 0.0555 |

Firm contact sets both geom and explicit-pair solref `[.002, 1]` and solimp
`[.99, .999, .00002, .5, 2]`, without changing friction. It suppresses loaded
flips on the tracked pieces but does not stabilize the pile. Thickness also
suppresses flips and the worst-piece ratchet, but other mm-scale drift persists.
This supports a contact-shell contribution, not a sufficient explanation of all
creep. In particular, eliminating loaded flips on these three pieces does not
eliminate their motion.

The reconstruction control shows sensitivity even to equivalent-geometry
recompilation/vertex ordering; compare against that control, not only the
original binary. During development, copying a compiled geom's quaternion
directly onto a newly compiled mesh was found to mishandle changes in its
principal-axis frame. The builder now transfers the authored pose through the
old/new mesh intrinsic transforms, with a regression test. The original merged
result was rerun with the fix: identical 8.058 mm drift, 52.23 s wall, 0.1915x.
Early **v1** `thick100um-three` and `thick500um-three` files were invalid
development runs and are excluded; use the committed **v2** thickness results.

`qualify_pile_shells` extracts each of the three part templates and invokes the
existing catalog `qualify()` unchanged: three orientations, 4 mm drops, 3 seconds
each. All 9 original and all 9 thick-shell drops pass; maximum transient
penetration is 545 micrometres original versus 715 micrometres thick, with final
velocity norms at most 2e-7 for these thick parts. This confirms compatibility
with that limited test, not cavity insertion, stacking or robot grasp fidelity.
Raw follow-up evidence is in `outputs/physics_benchmark_v2/`.

## Diagnosis and falsification

| Hypothesis | Falsifying observation / current evidence |
|---|---|
| Admission accepts motion | Would be falsified if every accepted piece already satisfied a strict long-window displacement bound. Source instead allows 1 mm/s net drift and, at timeout, up to 10% of pieces moving as much as 5 mm. This is a confirmed classification bug. |
| Merely pyramidal friction | Would be falsified by creep under elliptic. Baseline is already elliptic and creeps; changing to pyramidal is worse. |
| Friction impedance ratio alone | Would be falsified if impratio 10 still exceeded the drift envelope. It does; drift decreases but remains several mm. |
| Missing no-slip iterations | Would be falsified if baseline already used no-slip. It uses 10; unchanged no-slip repeats identical drift. Removing it changes the trajectory, not elimination of creep. |
| Integrator alone | Would be falsified by creep with implicitfast. Baseline already uses implicitfast. No claim about every other integrator. |
| Timestep resolution alone | Would be weakened if halving timestep still left mm-scale creep. It does, although drift decreases; convergence is not established by two timesteps. |
| Contact softness alone | Would be weakened by persistence under a changed contact time constant. Geom-only 2 ms changes worsen drift, but explicit table pairs remain unchanged: this does not exclude other solref/solimp choices. |
| Thin-shell/contact tessellation | Would be weakened by unchanged drift/contact behavior after exact coplanar merging. Drift and penetration change substantially, confirming sensitivity, but not proving geometry is the sole cause. |
| Native sleep solves realism | Would be falsified if drift accumulated before sleep or sleep changed the outcome. Both happen; sleeping speeds up a different final trajectory. Wake-on-robot-contact is not qualified. |

## Opt-in admission and limitations

`pile_task_generator --airborne --strict-settling` uses
`displacement-envelope-v4`: all pieces must remain within a 0.1 mm conservative
surface-displacement bound (translation + bounding radius * rotation) of a
window's initial pose **at every physics step for 10 continuous seconds**.
Exceeding the bound restarts the window. Timeout is 30 seconds; the legacy
bounded-mover override cannot admit this metric. Tests cover slow translation,
slow rotation, out-and-back cancellation, and static admission. This is a
bounded drift criterion, not a proof of permanent equilibrium.

Legacy admission remains the default pending the yield/cost decision.
Saved generator states now retain stationarity and solver receipts rather than
discarding them when capturing the final runtime model after view-wall changes.

**Recommendation:** retain production solver/catalog defaults, use v4 for
experimental admission and inspect rejection/yield cost before promotion.
Keep planar merging and sleeping experimental. In particular, do not recommend
sleeping as a substitute for stationarity or a whole-part convex hull that
closes cavities.

Not completed: fresh-generation acceptance fraction/extra cost; a settling/drop
throughput workload distinct from saved holds; native parallel-generation yield;
full-catalog `qualify()` reruns; part-on-part and real robot grasp-and-lift
qualification including `robot_obstacle_penetration`; wake-up realism for sleep;
CoACD/V-HACD or other approximate decompositions. Synthetic merged-ring tests
confirm open-cavity passage and supported rest, not LEGO grasp realism.
The three saved-pile holds are not a fresh-generation yield estimate.

The review sample new_20260511_0001 has state and plan but no retained binary
model (the recording code removes its temporary model); it was not reconstructed.
Its receipt records 12.417 simulated seconds in 854.19 generation wall seconds,
but that is not directly comparable to the saved holds.

## Reproduce without modifying data

```bash
PILES=/Library/MgardnerWeb/private/data/lego-robot-data/lego-canonical/piles
uv run --frozen python -m so101.benchmark_pile_physics "$PILES/pile_0104" \
  --output outputs/physics_benchmark_v2/pile_0104-baseline.json
# Profiles: baseline, elliptic, noslip, implicitfast, sleep, half-timestep,
# geom-solref-2ms, pyramidal, no-noslip.
uv run --frozen python -m so101.merge_pile_shells "$PILES/pile_0104" \
  --asset-root "$PILES/assets/robot-model/assets" \
  --output outputs/physics_benchmark_v2/pile_0104-merged
uv run --frozen python -m so101.benchmark_pile_physics \
  outputs/physics_benchmark_v2/pile_0104-merged \
  --state "$PILES/pile_0104/integration_state.json" \
  --output outputs/physics_benchmark_v2/pile_0104-merged.json
```

For thickness-only experiments append `--no-merge --half-thickness-mm .1` to
the model builder; repeat `--only-body object_00066` etc. to change selected
pieces only. Omitting `--only-body` changes all piece shells. For force/normal
diagnostics append `--sample-seconds .01 --contact-body object_00066` etc. to
the hold benchmark. The `firm-contact` hold profile is also experimental.
To repeat the selected-part drop qualification:

```bash
uv run --frozen python -m so101.qualify_pile_shells \
  outputs/physics_benchmark_v2/pile_0104-thick100um-three/model.xml \
  --body object_00066 --body object_00018 --body object_00051 \
  --output outputs/physics_benchmark_v3/qualify-three.json
```

Use new output names: both tools reject existing destinations. Sleeping must be
enabled before allocating `MjData`; enabling it only after allocation fails.
These tools do not change production collision catalogs or models. Each
benchmark is single-threaded; do not run more than half the host's cores at once.

## Paired fresh-generation yield protocol

**Stopped at Matt's direction:** solver/admission experiments were superseded by
solid collision geometry work. The coordinator's interim snapshot was 7/30
pairs, legacy 4/7 and strict 0/7. Both workers then finished their current paired
cases and were paused before the old pool was terminated. At the clean stop,
10 paired cases were complete; two newly entered but unfinished proposal
directories are excluded. All receipts are retained in `outputs/settling_yield_v1/`;
no workers from that run remain.

| Pieces | Completed pairs | Legacy admitted | Strict admitted | Median legacy settle wall s | Median strict settle wall s |
|---|---:|---:|---:|---:|---:|
| 20 | 4 | 2/4 | 0/4 | 61.8 | 753.4 |
| 40 | 3 | 2/3 | 0/3 | 573.9 | 1615.9 |
| 60 | 3 | 1/3 | 0/3 | 1054.0 | 2572.1 |

Settle medians exclude shared drop/preparation rejections, which never reached
settling. This is a prematurely stopped pilot, not the requested full 30-case
yield estimate and not a production recommendation.

Among legacy-admitted, strict-rejected piles, the subsequent 10-second holds
showed the following piece-level drift:

| Pieces per pile | Piles held | Pieces measured | >0.1 / >1 / >5 mm | Median / p90 / maximum translation mm |
|---|---:|---:|---|---|
| 20 | 2 | 40 | 30 / 10 / 4 | 0.378 / 4.127 / 45.974 |
| 40 | 2 | 80 | 62 / 33 / 1 | 0.802 / 3.129 / 6.252 |
| 60 | 1 | 60 | 55 / 25 / 1 | 0.848 / 1.967 / 8.472 |

`benchmark_settling_yield` evaluates 10 fresh proposals at each of 20, 40 and 60
pieces, with at most two workers. Each case runs actual full-catalog airborne
generation with sampled obstacles. It saves the complete post-drop model/XML,
plan and integration state, then runs the real legacy and strict generator
admission paths from that identical state. Strict replay avoids duplicate drop
physics; both branches still perform their own support/task/reset admission.
Legacy-admitted cases rejected by strict settling receive a further 10-second
hold, recording their full per-piece drift distribution.

Receipts distinguish settle rejection from downstream rejection, report measured
settle wall time separately, and estimate comparable strict fresh-generation
wall time by replacing its replay preparation cost with the shared original
pre-settle preparation/drop cost. This estimate is labeled explicitly; it is not
a second measured drop. Per-case results checkpoint after each stage. The
summary counts only completed paired cases.

```bash
uv run --frozen python -m so101.benchmark_settling_yield \
  --catalog "$PILES/../pieces/catalog.json" \
  --model-root "$PILES/assets/robot-model" \
  --workers 2 --per-count 10 \
  --output outputs/settling_yield_v1
```

## 100-copy 3001 solid-collision comparison

Both original-shell and solid runs completed. **The solid candidate is faster
and reduces drift, but is not creep-free**, so a MuJoCo production/catalog-wide
rollout is not recommended on this evidence.

Both piles use 100 copies of 3001, seed `20261213`, the same production airborne
drop/contact settings and legacy admission, with no sleeping or solver changes.
The solid run replays all 100 exact positions/quaternions and all 25 spawn times
from the original run. Recomputed pile-height metadata differs, as expected.
This is a minimal table/pile experiment, not a robot-throughput measurement.

The generic converter intersects oriented visual triangles with horizontal
planes, classifies material by winding, triangulates the resulting polygons
without closing their holes, merges convex planar patches, and extrudes them
into solid convex meshes. There are no 3001 dimensions/features hardcoded in
the decomposition. The 3001 source has three exact prismatic layers; conversion
took 0.086 seconds and reduced 700 collision geoms to 61. Nonprismatic surfaces
instead use explicitly approximate midpoint slices and are not certified.
Original explicit mass and inertia are retained.

| Metric | Original triangle shells | Layered convex solids |
|---|---:|---:|
| Piece collision geoms, 100 copies | 70,000 | 6,100 |
| Drop simulated time, s | 2.4 | 2.4 |
| Drop total wall time, s | 415.79 | 22.88 |
| Drop native stepping wall time, s | 154.85 | 20.22 |
| Drop peak contacts | 8,611 | 1,861 |
| Drop peak penetration, mm | 1.710 | 1.682 |
| Legacy settle simulated time, s | 12.001 | 7.009 |
| Settle wall time, s | 2710.72 | 379.92 |
| Settle peak contacts | 9,518 | 2,450 |
| Settle peak penetration, mm | 1.558 | 1.442 |
| 10-second hold wall time, s | 2013.44 | 523.46 |
| Hold translation p50 / p90 / p95 / max, mm | 0.377 / 1.380 / 2.576 / 9.739 | 0.102 / 1.256 / 1.707 / 2.498 |
| Hold rotation p50 / p90 / p95 / max, degrees | 1.412 / 6.923 / 8.693 / 35.681 | 0.491 / 4.717 / 7.867 / 16.353 |
| Hold pieces above 0.1 / 1 / 5 mm | 75 / 16 / 1 | 50 / 15 / 0 |
| Hold peak contacts | 8,371 | 2,344 |
| Hold peak penetration, mm | 1.410 | 0.624 |

This is 18.2x faster dropping including model rebuilds, or 7.66x considering
native drop stepping only. Hold stepping is 3.85x faster, but throughput is still
only 0.00497x realtime originally and 0.0191x for solids. Maximum drift decreases
3.90x, yet the count above 1 mm barely changes (16 to 15): geometry alone did
not make this MuJoCo pile stable. Wall timings include concurrent host work,
including offline decomposition during part of the original hold.
Drift maxima are sampled every 50 ms plus the endpoint. Original legacy
admission used one timeout extension, accepted nine shifting pieces and a
2.205 mm/s maximum final speed; solids admitted at 0.734 mm/s without an
extension. Neither `settled` label is a no-creep claim.
Residual speed at the end of the solid hold reaches 0.298 mm/s.

A second unchanged 10-second hold from the solid endpoint still moves 49/100
pieces more than 0.1 mm: translation p50/p90/p95/max is
0.087/0.485/0.567/0.841 mm, with no piece above 1 mm. Its 489.4-second wall time
is 0.0204x realtime; sampled peak penetration is 0.158 mm. Waiting longer reduces
motion but does not establish a no-creep resting state. This supplemental hold
uses the saved-state benchmark's 100 ms sampling and energy measurement, not a
solver/contact intervention.

The quick seating check uses the central underside tube, a 1.6 mm-high probe
driven upward under a 0.05 N force limit, and a roof-overtravel check.
The 2.3 mm-radius clearance cylinder enters both models (9.81 micrometre target
error); the snug 2.4 mm cylinder does not enter either. A polygonal stud extracted
from the unchanged source visual surface also fails at nominal zero clearance
in both. Thus the cavity is retained, but full stud/clutch seating is **not
qualified**, rather than a claimed success based only on the undersized probe.

Both variants also pass the existing `qualify()` physical table-drop tests:
three orientations, 4 mm nominal visual gap, three simulated seconds each.
Solid final generalized velocity norms are at most 5.05e-8; maximum impact
penetration is 0.267 mm. The original appears to penetrate just 0.00286 mm in
that test because its 20 micrometre shell changes which 1 ms timestep first
detects contact. Expanding its start bounds by that shell offset to match the
actual exterior/table gap produces the same 0.267 mm peak in all three
orientations, without changing physics options. This controls the impact-phase
artifact rather than interpreting it as a 93x geometry regression. Only the
physical runs from `qualify()` are used: its hardcoded shell-specific cavity
attestations are not applicable to solids.

Stock CoACD at 0.5 mm concavity generated 73 hulls in 109.5 seconds, but blocked
even the 2.3 mm clearance probe: do not use that candidate. A 50 micrometre
threshold generated 10,724 hulls in 581 seconds and is also not recommended.

The apparent 0.86% volume loss is fully explained by the original non-manifold
surface's internal ceiling faces through tube-annulus material: their signed
volume contributes the entire 21.945 mm3 difference. The reconstructed union
volume is 2520.976 mm3; the source's signed-surface result, 2542.921 mm3, is not
the physical union volume. See `volume-diagnostic.json`.

Evidence: `outputs/solid_brick_v1/{before-100,after-100}/{result.json,pile.png}`,
`comparison.{json,jpg}`,
`seating-v2-{before,layered}.json`, and the per-method decomposition receipts.
The inspected pile render uses an explicitly bounded render-only model extent;
initial inactive bodies otherwise leave automatic near clipping beyond the
close camera. This does not change physics.

## Experimental whole-catalog conversion

**Superseded by the Rust-engine decision:** no further MuJoCo physics or bulk
catalog work is planned in this helper. Existing outputs/utilities are retained.
The geometry, section checks and closed-solid inputs remain engine-independent;
see `outputs/solid_compact_v1/HANDOFF.json` for partial-result/process ownership.

`so101.solid_collision_catalog` builds a separate, explicitly experimental
catalog; it never replaces the source. The current source manifest has 24,985
entries, but only 5,538 existing MJCF templates (4,763 previously verified and
775 previously unavailable). Entries without templates are listed as unsupported
rather than fabricated. Source physics-qualification status, authors, licenses
and dependency attribution remain visible.

Exact layered decomposition now selects a prismatic source Z, Y or X axis,
returning every solid in the original body frame. This covers sideways-extruded
parts without baking a part-specific feature list into the converter.
Section endpoints are welded by at most 0.1 micrometre: source primitive joins
otherwise leave measured 1 picometre to 56 nanometre cracks that make an entire
closed bore look topologically open. This bounded numerical repair is included
in the fidelity metadata; exact prismatic reconstruction is subject to it.
Nonprismatic parts use 0.2 mm midpoint slabs, retrying at 0.1 and 0.05 mm if
sampled fidelity checks fail. Conservative source-section checks reject open
boundaries that could silently fill cavities; internal cut faces may be ignored
only when both sides remain material at the tested points.

Publication gates check convex partition symmetric difference, sampled section
boundary error <=0.1 mm, sampled reference-volume error <=1%, and source/solid
hole-count parity. Nonprismatic reference volume uses two-point Gauss sections
within each interval. These are **sampled**, not certified maximum-error checks.
Per-part budgets are 50,000 source triangles, 4,000 solids, 512 layers and
90 wall seconds. Rejections/timeouts retain explicit reasons and any completed
candidate metadata; there is no whole-part-hull fallback.

The batch uses one worker, checkpoints per-part receipts and supports `--resume`
only when source/configuration/converter hashes still match. An interrupted,
unreceipted part directory requires inspection rather than being overwritten.
`converted-exact` / `converted-approximate` mean geometry compilation and these
checks passed, **not** new physics, grasp or clutch qualification.

```bash
uv run --frozen --extra collision python -m so101.solid_collision_catalog \
  --catalog /Library/MgardnerWeb/private/data/lego-robot-data/lego-canonical/pieces/catalog.json \
  --output /Library/MgardnerWeb/private/data/lego-robot-data/lego-canonical/collision-catalogs/section-solids-v1-20261213
```

**Bulk conversion is on hold and has not started.** The coordinator requires the
nonprismatic geom-count blow-up to be resolved, or an explicit trade-off approved,
before scaling. Thirteen-part pilot receipts and six selected models are backed
up in `outputs/solid_catalog_sample_v5`; the six z-buffer galleries are published
as `review/geometry/catalog-v1-{3020,3039,32523,3062b,3068b,4070}/`, alongside the
unchanged original 3001 images.

### Nonprismatic compaction experiment (three parts only)

| Part | Original thin plates | Sampled-fidelity slabs | Exact cross-slab column merge | Merged/original |
|---|---:|---:|---:|---:|
| 3039 slope | 352 | 3219 | 3000 | 8.52x |
| 32523 Technic beam | 1132 | 2352 | 2126 | 1.88x |
| 4070 headlight | 276 | 906 | 618 | 2.24x |

Within each slab, polygons are already convex-merged. Sloped/curved faces change
their section footprint, so demanding finer surface fidelity creates many
separate slabs: 3039 needs 229 layers and 4070 needs 232 at 0.05 mm resolution;
32523 has 40 layers. Repeated walls and rings multiply too. Exact matching-column
merging preserves total cell volume to floating-point precision but cannot
merge a staircase into a wedge: their union is genuinely nonconvex.

For scale only, at the supplied ~1 microsecond/contact estimate, a hypothetical
one-active-contact-per-geom workload changes from 0.352 to 3.219 ms/step for
3039, 1.132 to 2.352 ms for 32523, and 0.276 to 0.906 ms for 4070 before column
merging. These are **not measured contact counts or speed predictions**.
Geom count also affects broad/narrow-phase work, and real contact multiplicity
depends on pose and nearby pieces.

The approved next test Boolean-unions the reconstructed cells with stock
`manifold3d`, then runs stock CoACD with preprocessing **off**, a requested
128-hull budget and 0.05 mm sampled concavity threshold. Unlike the failed
original-surface CoACD experiment, input surfaces are genuinely closed.
Independent source/solid sections report boundary, material-area and cavity-hole
errors; Boolean union volumes are checked too. Results remain experimental and
must beat each original geom count without silently filling cavities.

The first closed-union attempt was stopped and invalidated: it contained
77/85/30 components on 3039/32523/4070. One component carried effectively all
volume; remaining flat Boolean slivers together had absolute volumes only
1.00e-22/2.85e-24/6.95e-25 m3. Their positions/volumes are retained in
`outputs/solid_compact_v1/union-repair-v2/`. Native tolerance/simplification alone
did not clean them. The repaired input adds a 0.051 micrometre half-width
Minkowski cube per cell before union, then <=0.01 micrometre native simplification.
Total surface movement is bounded by 0.09834 micrometre relative to the cells;
gaps <=0.1 micrometre receive positive overlap. All three inputs now have one
connected component and exactly two incident faces per indexed mesh edge.
Volume growth is measured explicitly, approximately 0.009--0.011%.
Only these repaired, validated inputs are used in the restarted CoACD tests.
