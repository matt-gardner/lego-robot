# New opt-in LOCAL-FK R3 wrist sensor — CPU22-state checkpoint

## Producing-layer change, not an old-gate workaround

`experimental-live-wrist-local-R3-v1` is a NEW schema/output. The existing
`rust_wrist_labels.py`, historical label/hash files, R3 component source,
teacher/data eligibility and runtime defaults are unchanged. No old exact gate
is cleared and nothing is admitted.

`LiveWristSensor.from_owned_helper` explicitly validates the published R3
component's OWN CPython full-API helper/source/header/ABI receipt. The source
component itself remains unchanged. No import-time compilation, guessed offsets,
shared-library patch, global fenv/error/thread setting or warning suppression.

The new chain consumes EACH HOST'S actual local FK:

1. Validate/stage the complete named portable joint/free-body qpos assignment
   BEFORE mutating actual local data. Run local `mj_forward`, not a dynamics step.
2. Use actual local `data.geom_xmat/geom_xpos` to transform every actual target
   box corner/compiled mesh vertex, via exact R3 row-dot followed by explicit
   Python binary64 translation addition.
3. Subtract the actual local camera origin using Python binary64, then use one
   exact R3 product-sum per actual camera-basis component. Optical depth=-Z;
   guarded positive-depth scalar projection uses the unchanged320x240 intrinsics.
4. Report body-origin center/COM, unoccluded geometry bound and explicit
   uncertainty. No NumPy BLAS matmul/dot/einsum, NumPy norm, old projection helper
   or `errstate` is called. No captured foreign/canonical FK operand is substituted.
5. Fingerprint actual qpos/body/COM/camera/geom arrays and numeric source model.
   Require exact current local-FK binding and prove capture did not mutate it.
   The same actual data object is left ready for genuine live RGB rendering.

The arithmetic is deliberately specified, not asserted bit-identical to old
backend operators. Exact R3 means correctly rounded exact three-product sum;
ordinary scalar subtraction/addition/mul/div retain the written binary64 grouping.
Independent high-precision geometry checks accuracy. This does not fix upstream
cross-host FK differences or prove any historical typed/hash gate.

## Explicit unresolved boundaries and visibility

The caller MUST supply depth/pixel uncertainty margins plus provenance. They are
labeled EXPERIMENTAL annotations, not silently installed production tolerances.
The CPU characterization uses1e-9m/.001px. Those are not globally qualified bounds.

- Near/far/optical/image boundaries are flagged. Center decisions and full target
  geometry decisions have separate uncertainty lists; one is not silently
  substituted for the other.
- Center frustum membership becomes `null` at an uncertain center boundary.
- Zero/behind/overflow projection is guarded and explicitly unresolved, not
  divided through or hidden with warning filters.
- Target geometry crossing clip planes gets NO invented projected box; it says
  exact clipping or live segmentation evidence is required.
- Every row says visibility remains unresolved without actual occlusion or
  segmentation evidence. In-frustum origin is NOT a visibility/grade/admission.
- Static render-hidden target geometry is rejected without modifying groups.
  Source camera/geometry/material changes require a new explicit sensor rather
  than reusing a stale cached target geometry signature.

Metadata/helper/model signatures are snapshots, not mutable aliases. The initial
new unit-test failure caught an untyped zip mismatch on incomplete mappings;
full staged mapping validation fixed it before any model/data mutation. Failure
log is preserved; no GPU retry or old-source patch occurred.

## Actual CPU validation — all22 states, no favorable subset

`validate_live_wrist_sensor.py` writes ONLY
`NEW-local-R3-sensor-rows.jsonl` in a NEW output directory. It verifies source
state/file/XML/asset pins and uses `RuntimeWarning`-as-error around the entire
local-FK+sensor chain. No old label helper, RGB renderer, native restore/step,
normalization, model/optimizer or admission call.

| Population | States | Actual target vertices/state |
|---|---:|---:|
| Real VIEW FIRST/MID/FINAL | 3 | 72 |
| Real GRASP FIRST/MID/FINAL | 3 | 738 |
| Real PLACE FIRST/MID/FINAL | 3 | 738 |
| Full historical original hold diagnostic | 13 | 738 |

All22 retained, zero RuntimeWarning events under warning-as-error, zero unresolved
boundaries in these NATURAL poses. Synthetic boundary tests below are separate;
this is not evidence that clip/occlusion cases cannot occur.

Independent80-digit reference uses only compiled LOCAL model attributes and
actual assigned qpos, never runtime/foreign FK arrays as reference operands.
Maximum differences over the full22-state population:

- Center UV:2.0379213045860293e-13px.
- Center optical depth:1.2222368717479004e-16m.
- Full target geometry bbox:3.6427173743519947e-13px.

Reference comparison itself is outside timed production-chain work. All original
states are present, including the13 that failed historical exact comparison.
The new arithmetic does NOT rewrite them into a passing old label schema.

Two completed CPU reconstructions produce byte-identical NEW row files,
SHA599134728c407a76ae50512621ba902d4082d0828adb941e67387b902135f4db.
The second adds actual runtime identity to its separate validation receipt;
no row/operator/data-population changes or favorable timing selection.

### Honest CPU cost

Second-run mean actual local FK+sensor capture, one call per original state:
VIEW1.256ms,GRASP10.874ms,PLACE10.788ms,original13 hold10.722ms. These are CPU
characterizations, not controlled old/new training speedups. Larger738-vertex
parts make the new numerical work material. The earlier packed-camera
12.48% live tensor-pipeline improvement cannot simply be called a net training
gain after adding this new label work.

Practical integration should avoid duplicate FK: if an actual renderer/dataset
already mapped the state, call `capture` with its exact current `data_binding`.
Or let `capture_portable_state` map/FK once, then render the SAME data and verify
the binding again. Numerical per-state metadata may eventually be cached only
under exact actual local-FK/model/arithmetic/uncertainty identity; no such cache
or stored-RGB substitution is implemented or authorized by this report.

## Tests / provenance / limits

Sixteen CPU tests pass: analytic projection, actual local-state binding, runtime
warning-as-error+BLAS/norm/errstate tripwires, optical/near/far/image boundaries,
geometry-crossing vs center-decision separation, stale qpos/body center rejection,
source/model/material mutation rejection, snapshot metadata and hidden-target
rejection without a visual-twin edit. Owned helper already existed and was
reused; it was not rebuilt in response to a transport/model error.

Actual runtime: Mac Python3.12.16/MuJoCo3.17.0/mpmath1.3.0,
MuJoCo dylib454d51fa...; helperb6067fff..., CPython header/source/ABI pins in the
owned build receipt. Original dynamics source native04a84140... is data provenance,
not a claim that the Mac helper ran that Linux binary. PLACE remains explicitly
an UNQUALIFIED SOURCE CANDIDATE pending the separate parent audit/provenance gap;
all source status is retained, no forced grade/admission or invented old hashes.

This new CPU chain does not import Mitsuba, so it avoids its backend-discovery
path. **The earlier Metal experiment's LLVM initialization warning remains
present and preserved.** Zero RuntimeWarnings here is not a system-wide
warning-free claim, old Accelerate cause diagnosis or old-gate clearance.

## Recoverable source and artifacts

- Source prototype19f5b89: `src/so101/live_wrist_sensor.py`, tests.
- New validation producer: `scripts/validate_live_wrist_sensor.py`.
- `DATA/outputs/live-wrist-local-R3-cpu-v1/`: owned helper/receipt,
  checkpoint/final source bundles, original caught mapping-domain test failure,
  actual22-v1 and actual22-v2 new rows/validation, this report and CPU test logs.

`DATA=/Library/MgardnerWeb/private/data/lego-robot-data` on native Mac.

Next step is CPU extended adversarial controls and an immutable prospective
VIEW/GRASP/PLACE+nearclip/occlusion/image-boundary protocol. No new GPU experiment,
production sensor wiring, packed global adoption or data eligibility follows
from this CPU checkpoint by itself.
