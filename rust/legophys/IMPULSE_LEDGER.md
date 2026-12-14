# Observational SI impulse/couple ledger — 0.5 port

## Boundary and exact pins

This is an additive observational API directly on publishedmain
`6d591a742c38ab1f4f0e13456583a60651b8b8f8`, not a wholesale merge of the older
0.4 diagnostic/frozen/solver-search history. Default disabled; no solver,
settings, tolerance, budget, damping, friction, force, material, timestep,
grading/admission or production runtime changes. Annular metadata/geometry/
material patches, caches, strict import and legacy read-only APIs remain intact.

New native SHA256:
`aebdbe97a99ee6311a496572d21b34f983d6e38ab5ded613b09f59e5da4a183f`.
Wheel `legophys-0.5.0-cp312-cp312-manylinux_2_35_aarch64.whl` SHA256:
`8445836cf367d9f041f31caa99e20dee5b0e880e9dce98d20866a9b8692c94fe`.
Published0.5 comparison native SHA256:
`5c5249970db0f4f8f39b31b787c17e08874a254b73956f33937142ae5efba4fc`.

Package0.5.0 and snapshot05 remain unchanged. **Snapshots are SAME EXACT NATIVE
BUILD ONLY**, even if version/frame match. Never load an old0.4/0.5/Mac snapshot
into this native. Tests construct fresh XML/portable states or primitive/catalog
worlds; reset/restore checks create snapshots in this exact new build only.
MuJoCo compilation/FK/visual mapping is allowed; mj_step is patched to raise.
Parent independently validates before integration; no activation is performed.

## Python API and lifecycle

```python
world.configure_impulse_ledger()  # enabled=True; invalidates old evidence
world.step(1)
view = world.impulse_ledger(body_id=1)
interval = view['last_native_interval']  # None until a native tick is recorded
world.clear_impulse_ledger()  # keeps enabled config, increments epoch
world.configure_impulse_ledger(False)  # invalidates and disables
```

* Static body0 and dynamic body1..N are valid body filters; unknown nonnegative
  IDs raise ValueError. Arm links0..5 have separate typed identities with null
  body IDs; arm link0 never aliases static body0.
* `instance_id` is process-local, not a persistent cross-process identity.
  Configure/clear/spawn/arm addition/successful reset advance epoch and clear
  evidence. Detector-only settlement configuration does not erase force evidence.
* `step(n)` keeps only the **last ONE native interval**, never a batch sum.
  `step(0)` preserves it. `pre_tick`, `post_tick=pre_tick+1` and `dt_s` identify
  the interval; average force from its impulse divides by this dt only.
* Failed reset is fail-atomic. Successful same-build reset retains the receiver's
  enabled configuration/logical instance but invalidates evidence and advances
  epoch. Restore creates a disabled observer with a new instance and no interval.
  Observer configuration/evidence are skipped by snapshot serialization.
* Readout does not step/re-solve/mutate caches. Capture is thread-local and scoped
  to one owned native tick with abort cleanup. Before stepping, the preceding
  interval is cleared so a failed step cannot present it as fresh evidence.
* Body filtering limits pairs, gravity and body pose corrections. Joint changes,
  actuation, coverage and counts remain GLOBAL, explicitly identified as not
  direct body forces. Do not duplicate those global channels per body.

## Interval schema, units and references

Schema tag: `legophys-impulse-ledger-prototype-v1`.

| Pair field | Meaning |
| --- | --- |
| `a`, `b` | Typed static/pile body or arm-link endpoints. |
| `subshape_id`, `subshape_resolution` | Producer child ID, or null with `unresolved` for lost compound attribution / `root_shape` for known root. Null never implies child0. |
| `application_point_world_m` | Actual shared numerical application point, not an alternate surface witness. |
| `impulse_on_b_world_ns` | World linear J on B; A receives -J. |
| `normal_impulse_on_b_world_ns`, `tangent_impulse_on_b_world_ns` | Signed vector decomposition using `normal_world`. |
| `pure_couple_on_b_world_nms` | World pure couple C on B; A receives -C; separate from lever-arm moment. |
| `moment_reference_a_world_m`, `moment_reference_b_world_m` | Explicit references for the actual native lever arms. |
| `moment_on_a_about_reference_world_nms`, `moment_on_b_about_reference_world_nms` | `rA x (-J) - C` and `rB x J + C`; shift references before summing world-origin moments. |
| `signed_gap_m`, `speculative` | Producer constraint-evaluation gap/classification, not a cold post-step contact query. |
| `producer`, `phase` | Producing site and solver_final / velocity_repair. |

Endpoint `moment_reference` distinguishes dynamic COM, static pose origin and
arm link-frame origin at constraint evaluation (not an invented arm COM).
Coupled late repair applies a lever arm evaluated BEFORE geometric correction,
even though the native update orders the pose correction first. Its explicit
label is `com_at_constraint_evaluation_before_geometric_correction`; do not
silently relabel it as current COM.

SI conversion uses native reference mass0.00267006731413kg: raw linear
reference-mass*mm/s times referenceKG*0.001 gives Ns; raw pure couple/lever moment
times referenceKG*1e-6 gives Nm*s. Independent body momentum checks use actual
supplied mass and tensor. FINAL solver impulses are recorded once, never added
to warm impulses again. No legacy jaw gap/force visibility filter defines ledger
completeness. Gaps/rows may be speculative; recording is not convergence proof.

Other channels:

* `gravity`: per-dynamic-body world impulse Ns, separate from contact pairs.
* `pose_corrections`: actual COM translation m / rotation vector rad;
  `not_a_force=true`. Do not divide position/rotation by dt to invent force.
* `joint_changes`: actual generalized q/dq corrections rad/rad/s, optional typed
  endpoints/joint index. `represented_by_pair_impulse=true` marks a coupled
  update already represented by a pair record; never double count it.
  `not_a_direct_body_force=true` throughout.
* `actuation`: actual controller-time q/dq, motor and aggregate-bias generalized
  impulses Nm*s and native M(q), row-major6x6 kg*m2. Native velocity update uses
  **motor minus bias**. Bias includes gravity/Coriolis/velocity terms without
  decomposition; these channels are not direct body contact forces.

## Producing sites and explicit incompleteness

Final pile rows are recorded after all solve/refinement passes and before cache
copy; final arm/body and self rows before their cache copy. Arm row templates
register actual endpoint identities during prepare; self's native static
sentinel is never interpreted as the other endpoint. Late pile and arm/body
velocity repairs are recorded at their actual body.apply producer. Generalized
arm-only stabilization/limits and body geometric corrections are separate.

Named producers include `pile_f64_static_face_solver`, `pile_native_solver`
(including native annular-refined rows), `pile_postintegration_velocity_repair`,
`arm_body_native_solver`, `arm_self_native_solver` and
`arm_coupled_body_velocity_repair`. Annular geometry remains the unchanged0.5
native refinement; the ledger does not replace it or infer analytic declarations.

`body_velocity_impulses_complete=true` means dynamic-body applied velocity-impulse
bookkeeping ONLY. Registered/final row counts, final-pass marker, metadata misses
and drops are checked. `full_arm_momentum_complete=false` and
`physical_angular_conservation_validated=false` always. Arm worlds also have
`static_reaction_impulses_complete=false`: an unpaired arm stabilization changes
dq without applying an opposite static-body impulse. No reaction is invented.
Explicit missing-accounting labels remain:

* `full_arm_generalized_stabilization_impulses_not_derived_from_recorded_dq`
* `static_reaction_of_unpaired_arm_stabilization_not_inferred`
* `arm_bias_gravity_coriolis_decomposition_not_exported`

Armless controls can have complete static APPLIED-impulse bookkeeping, not
physical/static-child attribution certification. Deepest-contact projections may
lose exact child IDs; `unresolved_subshape_endpoints` counts unresolved endpoints
in pair records, not unique children or joint-change entries.

A100000-record observation cap covers stored pair/gravity/pose/joint/actuation
records; templates are separately bounded. Any drop/metadata loss invalidates
coverage, never changes physical budgets. Templates are discarded after final
recording. `model_only=true`, `hardware_validated=false`. Net momentum closure
does not certify individual normal multiplier fidelity, uniqueness, convergence,
hardware calibration, grasp/full-task success or force/admission flag promotion.

## Qualification and interpretation

* Minimal source checkpointbd610ba/wheel and report were delivered BEFORE broader
  qualification:57 teacher ticks +1500 explicit two-annulus stack ticks exact
  published0.5/new off/on; five late tick57 repairs totalJz0.0006380670713824858Ns.
*43 release Rust tests pass (39 baseline +4 ledger). Existing installed API,
  settlement/radius, catalog, option flags, welded inertia, MJCF and full annular
  drop/stack/bore/filled/child-transform/strict-boundary controls pass unchanged.
* Published0.5/new off/on full teacher32600 ticks/163 transitions, solid2800 ticks/
  14 actual grade dicts, fresh primitive grasp5000 ticks and five force controls
  totaling6200 ticks are exact. Teacher/solid also match old0.4 records where the
  fixtures are equivalent. Real self contact exercises nonzero arm4/arm0 rows.
* Teacher four residual arrays exactly match qualified0.4 diagnostic evidence:
  maximum linear6.64e-18Ns, frozen-I angular6.32e-20Nm*s, but full physical angular
  residual5.21e-10Nm*s matches separately measured orientation transport. Tilted
  control physical angular residual7.41e-8Nm*s remains an integration limitation,
  not an invented support force or a repaired physical conservation law.
* Fresh0.5 grasp selects target100 as before: lift64.926089mm, slip0.027096mm,
  arm depth0.021849mm; all unchanged gates/5000 ticks match published0.5. It is
  NOT a fix for old0.4 target52's preserved0.239003mm slip FAIL. The nine sampled
  0.5 target100 intervals contain no nonzero late arm/body repair producer; do not
  claim they repeat the old0.4 target52 repair event. The producing-site hook is
  ported unchanged and remains independently evidenced on the preserved0.4 build.

**Explicit0.5 branch coverage gap:** one further PREDECLARED fresh low-energy
fixture (see `ARM_REPAIR_FIXTURE_PLAN.md`, `check_arm_repair_fixture.py`) starts
from portable HOLD30000 with zero velocities,50um body shift, analytically
100um moving-jaw advance and200urad further closing over20 native ticks.
Published0.5/new off/on match all20 full signatures. Actual initial jaw overlaps
are45.702/45.120um, maximum body kinetic energy4.727e-7J. It exercises153 final
arm rows, but ZERO late `arm_coupled_body_velocity_repair` rows. The single branch
exercise attempt therefore did NOT qualify that producing site on0.5. No retry,
sweep, velocity/internal-state injection or fixture adjustment was performed.
Linear/frozen angular balance and pair/couple/reference identities pass for the
operations actually exercised; they cannot establish coverage of absent repairs.
The old0.4 target52 repair event remains historical, not fresh0.5 evidence.

## Reproduction

Use pinned separate baseline/new environments; all reference JSONs are portable
comparison records, NEVER snapshots to restore. From repository root set
`PYTHONPATH=$PWD/rust/legophys`. Native hashes are required by the scripts.

```sh
python rust/legophys/check_impulse_ledger.py --reference --teacher-root "$teacher" --native-sha "$published_sha" --output baseline-minimal.json
python rust/legophys/check_impulse_ledger.py --teacher-root "$teacher" --baseline baseline-minimal.json --native-sha "$new_sha" --output minimal.json
python rust/legophys/qualify_impulse_ledger.py teacher --mode reference --input "$teacher" --native-sha "$published_sha" --output teacher-baseline.json
python rust/legophys/qualify_impulse_ledger.py teacher --mode on --input "$teacher" --baseline teacher-baseline.json --native-sha "$new_sha" --output teacher-on.json
python rust/legophys/check_impulse_ledger_controls.py --mode reference --native-sha "$published_sha" --output controls-baseline.json
python rust/legophys/check_impulse_ledger_controls.py --mode on --baseline controls-baseline.json --self-trace "$trace" --native-sha "$new_sha" --output controls-on.json
```

Repeat qualification with modeoff and scenarios solid/grasp/annular using the
corresponding references. Grasp additionally takes --robot; solid takes the
logged-action fixture. The handoff REPRODUCE.sh names exact paths and all modes.

Per-native JSON export is not free; the old0.4 overhead report is separate and
not a0.5 speed claim. A read after step(200) samples ONLY its last interval, not
all200 intervals. No readout optimization or production activation is included.
