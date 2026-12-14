# PROPOSAL ONLY: deterministic derived labels, not a gate waiver

**Status: non-normative design for coordinator review.** No producer/helper,
physical data, comparison contract, normalization, renderer, model or library is
changed by this document. No new arithmetic experiment, GL/ray/Metal proof or
optimizer is run. Existing candidate002 strict failure and blocked appearance
preflight remain valid; old artifacts are immutable.

## Evidence and bounded conclusion

The completed ordinal0 CPU diagnosis proves common raw state/model/FK and
projection operands, followed by a one-ULP reduction difference. Parent's exact-
rational evaluation rounds to the Mac result, not the old Linux result. It is
therefore inappropriate to force consumers to reproduce an older less-accurate
bit pattern and call that mathematical correctness.

It does **not** prove a whole-chain fix. Original13-state comparison includes
ordinal10 camera/FK-output variation. Also the matrix-vector warning persists
with fresh main-thread fenv, despite finite visible arrays. The installed NumPy
extension links Accelerate NEWLAPACK/ILP64; a static import table does not identify
a faulting kernel. Both upstream-input variability and backend-warning cause
remain open issues.

## Candidate arithmetic component (requires approval before implementation)

For three common finite binary64 operands on each side, define the mathematical
reference:

`R3(a,b) = RN64(sum_i exact_binary_rational(a_i) * exact_binary_rational(b_i))`

Here RN64 is one explicitly specified round-to-nearest-even binary64 conversion
after the exact product/sum. This is **not** an unspecified BLAS reduction,
platform-dependent extended precision, or merely summing already-rounded
products. Parent's ordinal0 result establishes the desired reference for that
case; it does not certify all inputs or all label fields.

A future implementation could use exact integer/rational accumulation for the
small fixed inner dimension, with an independent oracle. It would apply only to
explicitly versioned **derived metadata** operations (e.g. supported 3-vector
projections/affine transforms), not Rust stepping, MuJoCo FK, source states,
physics parameters, GPU geometry, the SmolVLA model or render operators.

Decisions still needed before coding:

- Is the supported domain only the finite bounded actual-corpus operands, or
  all finite binary64 values? Overflow, underflow, cancellation, subnormals and
  signed-zero output policy must be explicit, not discovered opportunistically.
- Where are float32 mesh values exactly promoted to binary64, and where does
  the reference round after subtraction, transforms, division and clipping?
- Which fields are semantic outputs, and which are residual diagnostics bounded
  by their original rules rather than asserted bit-exact?
- How are reference operands bound to a source state, original mapping,
  calibration and compiled model? No hidden casts, reordered cell populations,
  synthetic history, dropped rows or filtering after visibility results.

This component can make **equal inputs** deterministic. It cannot turn unequal
FK/camera operands into equal inputs and must not silently quantize them.

## Ordinal10 remains a separate input-policy dependency

Two possible designs need explicit coordinator/producer review; neither is
implemented or automatically acceptable:

1. **Independent-local-FK design:** compute labels from each verified local FK
   result. Exact derived equality is required only when all relevant operands
   are exact; a differing local camera/frame remains an explicit mismatch.
   Deterministic dot products alone cannot guarantee all13 labels identical.
2. **Versioned canonical-operand design:** producer publishes immutable per-state
   reference operand buffers with dtype/shape/raw hashes and full provenance.
   Consumer independently verifies source/model/pose and the permitted camera
   relation before evaluating the reference derived arithmetic. This is a new
   comparison/derivation policy, not permission to substitute stale features or
   change the actual rendered camera. Geometry/world-frame differences cannot
   be excused using the existing camera-only tolerance.

Existing camera abs1e-12 equivalence is not a blanket tolerance for camera-space
XYZ, projected bounds, world geometry or physics. There is no proposed epsilon
increase or ULP threshold selected from the observed population. Any canonical
frame policy must explicitly retain and report local-vs-reference differences.

## Validation matrix for a future approved component

| Area | Required positive proof | Required negative/boundary evidence |
|---|---|---|
| Arithmetic | Correctly rounded reference on identical raw operands, both hosts | Wrong reduction order, cancellation, ties, domain edges and invalid operands reject/report |
| Source | Original raw states/actions/native/asset/XML/masks/grades hashes unchanged | Changed source, dropped fields/rows, history borrowing or wrong model refuses |
| Representation | Literal dtype/shape/stride/cell order recorded; source promotions explicit | Bool/float lookalikes, tuple/subclass aliases, layout/type changes cannot be erased by hashing |
| FK/calibration | Per-state raw input/FK buffers, not equal residual norms alone | Ordinal10 or any upstream difference remains visible; no automatic equivalence expansion |
| Derived population | All fixed original13 (and any separately assigned new model) evaluated | No state reselection, no silently excluded failures, no fitted held-out statistics |
| Warnings/fenv | No ignored unexpected numerical warnings; scoped state restoration | Invalid/overflow/divzero status or nonfinite intermediate blocks harmlessness claims |
| Regression | Old immutable candidate/manifest/strict gate preserved | New version cannot relabel old failure as an old pass |
| Appearance | Only separately authorized actual fixed-state sensor/render proof | Metadata-only success never implies Metal appearance, control or task success |

A cross-platform proof should report the **first differing intermediate** and
all semantic field outcomes, not merely a final loss or maximum residual.
No extra numerical probes are authorized by this matrix.

## Publication and readiness boundaries

If approved and validated, publish a **new** helper source and derived revision
with a new manifest/hash and an explicit arithmetic-contract identifier. Link
original states, roles/masks/negative lineage and old artifacts unchanged. Do
not rewrite candidate002, a prior producer fingerprint or a qualified physical
history. Compare exact outputs only for the domain the new contract actually
specifies.

This would resolve a producing/verification arithmetic component—not the
NumPy/Accelerate backend issue in general. Other unexpected warnings remain
fail-closed until separately understood. It also does not produce a training
consumer or make short masked windows satisfy production chunk/history defaults.
Any new TRAIN/VAL derivative, horizon/config change, normalization, optimizer,
actual control evaluation and learning claim needs its own explicit readiness
and scope. No optimizer smoke metric can substitute for those qualifications.

## Current handoff

Evidence remains in `DATA/outputs/actual-lm-Mac-numerics-v1/` and
`actual-lm-Mac-operator-probes-v1/`; exactly two isolated operator probes are
complete. This proposal is based solely on those retained results and parent
rational validation. It adds **zero** experiments and implements **zero** of the
candidate arithmetic or input-policy choices above.
