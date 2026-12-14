# Constant-HOLD producer defect: causal offline proof and future-only fix

## Finding

The LM requested a constant hold in both camera-driven held-piece records, but
the wrapper interpolated the **arm** targets from measured encoder positions
back to the previous commanded target over 12 x 100 ms intervals. Only the
previous gripper command had been kept constant. This is a **producer defect**,
not evidence of an engine jitter problem.

Actual full-hold shoulder/elbow command ranges:

| Recording | Shoulder | Elbow |
|---|---:|---:|
| Round-part recovery 002 | 0.31935 mrad | 0.28119 mrad |
| New square-part task 003 | 0.33844 mrad | 0.27536 mrad |

The native observer correctly reported motion under those changing commands.
Original actual tapes, teacher intent, outcomes and final motion failures remain
unchanged. No counterfactual trace has been substituted into an episode.

## Same-prehold offline comparison

Evidence directory:
`DATA/outputs/rust-demonstrations-v1/teacher-hold-command-audit-v1/comparison-001`

`comparison.json` pins both original prehold snapshots, native identity and
qualification hashes. Comparison SHA256 is
`e7550f4823f4da198f3d8e897ba576dfbe13ddb8b2360ed6ae380439183d7338`.
Each condition has a 2001-sample final-one-second JSONL
trace containing native time/tick, all commanded/actual joints and velocities,
gripper pose, and independent translation plus radius-scaled rotation paths.
The decomposition matches the native observer; recorded conditions reproduce
all recorded pre/post states and final observer values.

| Recording | Recorded command ramp | Same-state constant previous command |
|---|---:|---:|
| Recovery 002 | 0.376013 mm, **not settled** | 0.0000142631 mm, **settled** |
| New task 003 | 0.383884 mm, **not settled** | 0.0000811455 mm, **settled** |

Recorded worst link in both cases is `gripper`:

- Recovery 002: 0.192622 mm translation + 0.183391 mm radius-scaled rotation.
- New task 003: 0.198169 mm translation + 0.185715 mm radius-scaled rotation.

Physics, gains, forces, friction, timestep, geometry, start state and observation
budget were unchanged. Only the diagnostic command stream differed. These are
**offline counterfactual audit worlds**, not additional LM decisions, live
collection, corrected training trajectories or qualification upgrades. Both
constant-command conditions pass, so there is no residual failure to assign to
physics or reason to interrupt its separate 0.5 work.

## Producer correction

Commit `c255956` makes semantic HOLD return an exact copy of **all six** previous
commanded targets at every interval and therefore every native tick. No encoder
interpolation occurs. An explicit movement skill retains its previous bounded
interpolation semantics; it is not mislabelled a hold. The original request and
actual executed commands remain separate records.

Regression coverage checks exact six-target equality across 25 fractions and an
entire 2400-tick hold execution fixture, 12 identical interval targets, observer
configuration before the first tick, diagnostics/evidence on every tick and
separation from explicit movement. Actual comparison traces also verify exact
zero constant-command range, 2001-sample coverage and preserved original grades.

No new teacher collection was run for this diagnosis. A future actual record
will identify the corrected producer revision rather than pretend old records
used it. The original limited relative-HOLD passes and original whole-scene
motion-budget failures remain independently inspectable; generic unsupported
lift/force qualification is unchanged.

## Scoped validation environment

The current repository AGENTS and memory guidance were reopened before testing.
No `commands.md` or skill-catalog pointer exists in this checkout/current memory
index; that generic reminder could not be resolved. Validation used the
already-working repository-scoped pytest targets in the private pinned 0.4
virtualenv. Software EGL was explicitly selected for the image-based integration
fixtures; no host environment/configuration, backend service, GPU trainer or
other session was modified.
