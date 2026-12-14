# Candidate002 CPU numerical diagnosis — no proof continuation

## Executive result

At **ordinal0**, portable state/qpos, all eight FK arrays, compiled camera,
center/COM/camera inputs, subtraction and separately rounded element products
match Linux **byte-for-byte**. The first captured difference is the three-term
vector reduction `matmul_xyz.X`, **one ULP**:

- Old Linux/reference label: `0.003069051605255665`.
- Mac original NumPy matmul AND dot: `0.0030690516052556656`.
- Parent independent exact-rational rounding: **Mac value is correctly rounded**.

Do **not** fix Mac by forcing the less-accurate old Linux bit pattern. This is
not a source-geometry difference at ordinal0. However the numerical problem is
not exhausted by that final bit: Mac emits warnings, and one isolated finite
matrix-vector replay **still raises divide-by-zero with fresh main-thread fenv
flags**. Backend/internal warning cause remains unknown. No harmlessness claim,
source/operator change, tolerance waiver, GL/ray/Metal continuation or training.

## Declared hypotheses and falsifiers

Before further tests/probes, the coordinator was sent:

- **H1:** identical original inputs/FK but differing operator/reduction results.
  Any earlier differing raw input/FK/subtraction operand falsifies an operator-
  only explanation. Nonfinite/invalid intermediates rule out calling this only
  harmless final rounding.
- **H2:** warnings are merely inherited main-thread floating exception flags.
  A warning after clearing FE_ALL_EXCEPT falsifies that narrow explanation.
  Main-thread flags do not identify worker flags or native kernels.

Only two isolated operator calls were authorized and executed: center-X vector
matmul and the first warning-producing bbox matrix×right-basis matmul. The
original helper/operand capture and one original13-state calculation population
are separate, not an optimization sweep. No additional sum/einsum/FMA alternatives,
thread-setting hacks, warning suppression or production fixes were attempted.

## Original-chain receipt and first differing intermediate

Original pinned helper `rust_wrist_labels.py` SHA
`52aa785955370fa754228ff4ab57762a1b5a16382cf602d0b2b53b44431fdff6`
and catalog helper `rust_demonstrations.py` SHA
`dc1fedadb3afe80d5f50aae4dfad2092c344bb1707ebcd6a2b662d4e8831782b`
are loaded as unchanged function ASTs, with private dependency resolution only.
The original state143 pre-state has canonical SHA
`e58bb82d6caaa4334bc142ac207d02720c5961a7476d9ffb69b126b578a62856`.
Candidate/manifest/XML/assets are checked unchanged. No Linux snapshot is restored.

The Mac receipt mirrors the original Linux producer receipt's actual chain:
raw state→qpos, helper mj_kinematics/mj_fwdPosition, world body/COM/geom/camera
arrays, center subtraction/bases/element products, matmul/dot, all61 exact local
and transformed world cells, bbox subtraction/XYZ/depth/UV/min/max/clipping.
Arrays record dtype, shape, strides, values, float hex, raw SHA and **raw bytes**.
The Mac receipt additionally records C/F flags and alignment modulo64, not full
memory addresses. These observer fields are not claimed identical to unrecorded
Linux allocator state.

The ordered comparison checks typed values/layout/bytes, **not equal residual
norms**. Parent separately reconstructed281 Linux/290 Mac arrays and confirmed
22 earlier operands/FK records exact. Mac helper versus a fresh mj_forward has
all eight raw arrays exact as well. Captured target-cell local vertices,
rotations, translations and world vertices are also exact at ordinal0. Only
center matmul/dot and downstream bbox XYZ/UV/depth/maxUV differ; the earlier bbox
world vertices, subtraction and bases are exact.

The original Linux receipt SHA is
`bfe6890f2103094ce504623c34556fa76453043640ad76b68f31bc5981dbe7ca`.
Parent exact-rational/first-difference receipt SHA is
`e0e7070e4560f2b2ec3e5d736d77842d16ed76a9e409eb65856c7f9a7a23a69e`.
The latter independently finds both exact real dot rounding and exact sum of
separately rounded products round to the **Mac** value. It is not a request to
rewrite old labels or a claim that every Mac result is correctly rounded.

## Warnings and exactly two scoped fenv probes

The original captured computations emit **126 warning events** with the always
filter:42 each divide-by-zero/overflow/invalid in matmul. This count includes the
original13 label calls plus the explicit ordinal0 bbox operand reconstruction;
it is not126 distinct teacher failures. Warning display is forwarded normally
and every message/category/phase/line is saved. Linux reference records zero.
All290 captured raw arrays and captured visible13-state derived values are
finite. Finite visible outputs **do not** certify unobserved backend intermediates.

Mac NumPy2.2.6 build config names **Accelerate**, with wheel compiler Clang15.0.0,
ARM NEON/ASIMD. Full build info is recorded, not changed. The receipt does not
supply a Linux BLAS build identity, so one is not invented.

An owned C helper, compiled against the host's actual fenv.h, uses correctly
sized `fenv_t` save/clear/restore, not guessed ctypes buffers. It operates only
on the diagnostic main thread. Original shared library/source/configuration,
NumPy error policy and thread settings are unchanged. Standard flag macros are
recorded, including FE_ALL_EXCEPT=0x009f (159); the installed header also names
bit0x80 FE_FLUSHTOZERO. No particular internal data lane/kernel is inferred.

| Isolated original operator | Fresh flags | Result / warning-as-error | After flags | Restored flags |
|---|---:|---|---:|---:|
| centerX vector3 @ original right list | 0 | `.0030690516052556656`, finite | 16 (inexact) | 16 |
| bbox matrix @ original right list | 0 | RuntimeWarning: divide by zero in matmul | **159** | 16 |

Both calls preserve rounding mode0/FE_TONEAREST and restore the complete saved
fenv successfully. Matrix logical operands are finite, abs(left)≤0.069824704,
abs(right)≤0.999959261. Warnings-as-errors does not return a matrix value; its
normal baseline outputs remain preserved in the first receipt instead of
rerunning with ignored warnings. The new status includes invalid/divzero/
overflow/underflow bits. Thus **merely inherited main-thread flags is falsified**.
This does not identify a faulting backend lane, worker state, kernel or prove
harmlessness. The two-call limit is respected; no production workaround follows.

The pinned original helper already has its original `np.errstate(divide=ignore,
invalid=ignore)` around UV division only. That code was not added or widened;
matmul warnings remain visible, and raw intermediates/finite flags are retained
independently rather than treating source warning policy as validity evidence.

## One exact/ULP population over all13 original states

Four states (2,4,8,9) are exact, nine differ. Per-derived-field exact/different
counts, maximum absolute delta and ULPs are in the summary; every original
per-state difference is retained. The population is not used to select a relaxed
gate or a visually convenient proof state.

Ordinal10 additionally has camera position/basis differences (absolute at most
2.22e-16, up to192ULP near small components), propagated projection/depth/bounds
and residual changes. Those are upstream projection inputs, so **ordinal0's
operator-only explanation is not generalized to all states**. Existing camera
abs1e-12 equivalence is not silently extended to derived geometry/labels.
Near-zero residual ULP counts can be huge despite tiny absolute deltas; both
measures and the source-defined mixed FK residual semantics are reported.

## Proposed next producer scope — NOT implemented

A deterministic correctly rounded three-term dot can be defined on **identical
binary64 operands** using exact rational products/sum followed by one specified
round-to-nearest-even binary64 operation. That would not change raw physical
states or label history, and parent ordinal0 evidence proves its reference value.
A new producing helper/revision could explicitly specify this arithmetic for
derived transforms/projections, with a cross-platform exact reference oracle.
It must not retroactively label the old Linux result correct or overwrite f6cbac.

This is only a proposed scope, not a proven whole-chain fix. It does not by itself
remove ordinal10 upstream FK/camera differences, explain the warning-producing
backend status, define treatment of camera-equivalent but nonidentical operands,
or certify all13 states. Those require explicit producer/comparison policy and
bounded validation. No fallback arithmetic, source patch, label tolerance,
CPU/GPU config change or new producer revision was implemented here.

## Artifacts and source

Under DATA/outputs:

- `actual-lm-Mac-live-preflight-v1/v2/v3`: all blocked preflight failures/source;
  v3 SHA0f8a35… remains false/zero renders.
- `actual-lm-Mac-numerics-v1/Mac_ordinal0_receipt.json`, SHA
  `57d121d26803fb51d1b9960ff5be311bbe4cf5af929c876224315eb5268066a7`.
- Same directory: `first_intermediate_comparison.json` SHA10f8df…, all13 report
  SHA950361…, full visible warning log, source archive, summary and bundle.
- `actual-lm-Mac-operator-probes-v1/operator_probes.json`, SHA
  `7cd95ba112c6a6b0ebf5e92165c0ef725cead9e2df45d5e9e53e1597c425d983`;
  owned fenv library/hash, compiler argv and both errors/outcomes preserved.
- Parent independent Linux/rational receipts remain separately owned under
  `actual-lm-Mac-numerics-v1/parent-validation/`, not rewritten.

Code: `diagnose_actual_lm_numerics.py`, `probe_actual_lm_matmul.py`,
`numeric_fenv_probe.c`, `summarize_actual_lm_numerics.py` in scripts/.
Tests validate raw-byte/negative-zero preservation, nonfinite evidence retention,
corrupt operand/stride rejection and first-stage logic without executing more
matmul probes. The full focused CPU suite passes **106 tests, zero skipped**.
No native subagents or other-session/service/global edits.

## Post-diagnosis read-only binary-provider pin (zero extra operators)

To make the unresolved backend issue actionable, read-only `otool -L`, `nm -u`
and build-load-command inspection pin NumPy's installed extension SHA
`cbf15cd30e2672b47a1cfc9aa82449d4eb0597a0d853e8697953568c1dc1468b`.
It links Accelerate.framework (current version4.0.0) and libSystem1345.120.2;
relevant imported symbols include `cblas_ddot$NEWLAPACK$ILP64`,
`cblas_dgemv$NEWLAPACK$ILP64`, `cblas_dgemm$NEWLAPACK$ILP64`,
`feclearexcept` and `fetestexcept`. Its Mach-O build declares minimumOS14.0,
SDK14.5 and linker951.9. The source matmul C loop and globally exported
floatstatus implementation symbols were not found in the installed wheel.

This identifies the linked provider/ABI, **not an executed function or faulting
kernel**. It is an additional post-diagnosis pin, not a retroactive claim of a
pre-probe binary check. `binary_provider_inspection.json` and raw inspection logs
preserve it. No third operator probe, dynamic tracing, library/configuration
change, source fix, relaxed gate or proof continuation occurred; the original
two-probe receipt remains SHA7cd95ba1… unchanged.
