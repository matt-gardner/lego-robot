# Proposed portable live-geometry and forward-RGB contracts — NOT ADOPTED

This is an explicit decision proposal, not a new tolerance in production. Neither
historical exact-label gate nor either diagnostic's exact-image gate is changed.
No old label/hash should be rewritten, no Linux/canonical FK operands should be
injected into Mac, and no teacher data is admitted by this document.

## Why a separately named contract is needed

Two independent facts make bit-identity a poor *sole* portable correctness test:

1. Same exact assigned qpos and source produce small, reproducible cross-host FK
   differences before projection. An exact dot-product component cannot fix them.
2. With the installed original camera, identical native-Mac source/profile/poses,
   same per-frame seeds and identical request order still produce different PNG
   bytes on repeats. The packed-camera diagnostic's stock-repeat pair differs in
   13 uint8 channels across eight of ten images (maximum one; maximum three
   changed channels in any image). Candidate differences are 11 and18 channels
   over two passes, also maximum one; this is **not proof** of an identical cause
   or permission to accept the candidate. Strict exact-image acceptance failed.

A practical contract should require immutable input identity plus independent
geometry correctness, then explicitly qualify the renderer's numerical
repeatability. It must not pretend historical byte equality was achieved.

## Measured errors, not extrapolated safety claims

`scripts/audit_portable_numerics_contract.py` revalidates the preserved ordinal10
raw float64 captures from both hosts against bytes/hex/SHA, and summarizes the
original13 derived-label state comparisons. It performs **zero** new FK,
projection/operator, label, render or native-step calls. Output:
`DATA/outputs/packed-perspective-render-v1/portable-numerics-contract-v1/measured-errors.json`.

| Preserved population / quantity | Maximum absolute difference |
|---|---:|
| Ord10 assigned qpos | 0, exact raw |
| Ord10 geom world positions (345 scalars/stage) | 2.77556e-17m |
| Ord10 geom rotation entries (1035 scalars/stage) | 4.44089e-16 |
| Ord10 camera position, after fwdPosition | 2.77556e-17m |
| Ord10 camera rotation entries, after fwdPosition | 2.22045e-16 |
| Old13 states, target camera XYZ/depth | 4.16334e-17m |
| Old13 states, projected pixel coordinates | 7.10543e-14px |

Only four of13 historical states are exact; finite outputs do not certify
unobserved arithmetic or the Accelerate warnings harmless. The zeros in camera
arrays immediately after mj_kinematics are initialization, **not real-pose parity**.
Use the post-fwdPosition camera for any geometry argument. Large ULP counts on
near-zero residual norms are not large physical errors, but neither are equal
norms evidence that the underlying arrays match.

Physics peer reports that existing native04 loader validation checks arm
translation against MuJoCo using atol1e-7 **and default rtol**, not an independent
tight orientation/camera qualification. It cannot be cited as one. No native
version adoption is needed or proposed.

## Proposal A: `portable-live-geometry-v1-draft`

### Exact identity and per-host reproduction remain mandatory

- Exact original XML/assets/catalog/source content and complete assigned qpos;
  explicit model compile options and joint/body/camera-name mapping.
- Truthful per-host Python/NumPy/MuJoCo/native binary/build identities. Different
  Mac native04 binaries are not interchangeable because their version strings
  match. Rust remains the sole dynamics owner; MuJoCo is local FK/labels only.
- A host must reproduce its own independently saved raw FK/camera receipt. Local
  geometry used for labels and rendering must be the same actual geometry; never
  replace it with a cross-host reference to force agreement.
- Preserve the original strict gate and failures as separate historical fields.
  A new schema/version/output is required for any newly qualified labels.

### Proposed physical bounds (for parent decision, not an accepted gate)

Predeclare a fresh, complete qualification population before evaluating it:
all original13 states, assigned full-command trajectory populations, and fixed
adversarial camera/near-clip/occlusion cases. No post-result favorable subset.

- Per-link and per-camera translation error <=1e-9m.
- Relative orientation error <=1e-8rad, measured robustly from SE(3), with rotation
  orthogonality/determinant checks; not only quaternion component or residual-norm
  equality. A stable atan2/skew/trace metric is needed near zero/pi.
- Independent projected centers and every transformed local-cell corner <=1e-3px
  at the unchanged320x240 camera. Also compare depth explicitly; a world-space
  bound alone is insufficient near the clip plane.
- Exact object/source/material identities and every categorical/discrete result.
  If an uncertainty interval crosses a near-plane, image-clipping, visibility or
  task-classification boundary, flag that state unresolved. Do not silently use
  the bound to force a boolean/grade/admission result.

These are proposed subnanometer/submillipixel engineering budgets, **not bounds
proved by the tiny observed errors**, and not a universal full-corpus guarantee.
Parent must approve the separately named contract and its population before use.

### Independent falsifiers required

1. Independently compose joint/link/camera SE(3) from unchanged XML joint frames
   and the actual assigned qpos, using a distinct high-precision reference math
   path. Check every link plus camera, not only end effector or camera residual.
2. Independently transform all original local geometry cells to world, compare
   centers/corners to actual local FK, then project by an explicit pinhole
   calculation. Include axis/handedness/fov/clip/normal conventions and inverse
   projection. Do not feed either host captured foreign operands.
3. Cross-check ray/triangle depth and object/material identity on deterministic
   pixel samples against independent geometry, including occluders and edge
   cases. A small whole-image RGB MSE cannot falsify a wrong tiny target.
4. Negative controls: wrong camera handedness, small known camera displacement,
   wrong mesh transform/material and stale previous-frame image must fail.
5. **Warnings are still a blocker.** No global suppression, inherited-flag excuse
   or safety conclusion from finite visible outputs. Either diagnose the
   offending backend, or separately qualify a new explicit mathematical
   projection implementation (e.g. the published exact-R3 component using EACH
   HOST'S actual FK operands). That source change still does not fix FK or clear
   this contract by itself. R3 remains unwired here.

## Proposal B: `same-host-forward-rgb-repeatability-v1-draft`

This is separate from portable labels and from the current failed exact-pixel
diagnostic. It does not lower resolution/spp/depth/history/model, change seeds or
replace live rendering with PNGs. No existing experiment is retroactively passed.

For parent discussion, a concrete future *qualification ceiling* could require
maximum uint8 channel difference <=1, changed-channel fraction <=1e-4 per image,
and normalized MSE <=1e-9, **plus all independent geometry/material/ray tests
above**. At320x240x3 this permits at most23 changed channels/image, not arbitrary
PSNR or target-region degradation. Those proposed ceilings were informed by
preserved failures and must be approved and tested on a new frozen held-out
population; they are not yet a justified universal renderer-noise model.

Required future experiment (not run/authorized by this proposal): balanced
stock-stock and stock-candidate repeats on a prospectively frozen scene/state/
seed population, preserve all per-pixel differences, and require candidate error
not to add systematic bias or exceed the predeclared ceilings in ANY image.
Include deterministic primary-ray hit/depth/material comparisons and deliberately
wrong/stale-image negative controls. Check the target region separately so a
whole-frame metric cannot hide a local failure. Document the complete source,
backend and input identities, and distinguish baseline repeat variation from a
candidate effect rather than asserting both share a cause.

Exact live provenance still applies at every consumer boundary: all fresh RGB
returns, preprocessing, bounded history-cache hits and actual model inputs must
match their own recorded tensor hashes. A nondeterminism contract is not a
license for stale caches, substituted images, altered actions/normalization, or
unobserved optimizer claims.

## Parent decisions requested

1. Keep seeking fully deterministic rendering, **or** commission the separately
   named forward-RGB repeatability qualification above? Current packed-camera
   performance is promising but cannot be adopted under the failed exact gate.
2. For portable labels, approve an independently falsifiable physical-geometry
   contract/population and a warning-free projection qualification plan, **or**
   retain historical cross-host exact-bit identity as a hard blocker? Do not
   silently waive it or claim equal-input R3 solved unequal FK.

No new qualification run, policy/optimizer update, source-label wiring, data
collection/admission, hardware/cloud access or service/library/configuration
change follows automatically from this document.
