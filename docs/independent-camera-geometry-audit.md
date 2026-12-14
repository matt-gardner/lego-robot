# Independent local-operand camera geometry falsifier

A new audit implementation composes rigid transforms at80 decimal digits using
an isolated mpmath context. It takes only compiled LOCAL body/joint/geom/camera
attributes and the complete assigned qpos. No MuJoCo FK-derived array, foreign
camera/FK capture, teacher label result or projection helper is a reference
operand. Rust dynamics and production labels/rendering are unchanged.

## What ran

- Ten CPU tests pass: analytic offset-hinge/nonzero-reference camera placement,
  nested hinge/slide/ball/free joints, pinhole handedness, quaternion sign/pi
  orientation, fail-closed unsupported/mocap/nonfinite inputs, and a wrong local
  geometry negative control. Tripwires forbid runtime FK/mju quaternion helpers
  and NumPy matmul/dot/einsum inside the independent reference.
- Original candidate002 full thirteen-state source population was recovered by
  canonical state SHA from the unchanged portable source tape. This is equivalent
  state content, not a replay or native snapshot restore. First state appears as
  row142post as well as its historical adjacent row143pre boundary; source side
  and exact state hash are recorded, not silently retagged.
- Original source XML, all17 asset bytes, episode/tape/candidate hashes and every
  compiled local operand array are pinned. Comparison calls local
  `mj_fwdPosition` once/state; reference calls no MuJoCo FK. No renders/native
  steps/label helpers/normalization/model/optimizer/admission calls occur.
- All13 bodies,115 geoms and one attached camera are compared per state, including
  translation, stable relative-orientation angle, rotation-entry errors and
  orthogonality. **All61 original target cells** are projected using every
  compiled mesh vertex, plus the eight corners of the one actual box cell.
  This is not a one-box proxy for the target.

Results on native Mac, NumPy2.2.6/MuJoCo3.17.0/mpmath1.3.0:

| Quantity | Maximum |
|---|---:|
| Pose translation error | 1.318740627410029e-16m |
| Relative matrix rotation angle | 6.075974312106571e-16rad |
| Rotation entry absolute error | 4.207306651764433e-15 |
| Rotation orthogonality absolute error | 8.414613315828696e-15 |
| Full target vertex projection absolute error | 3.483455084167394e-13px |

No warnings occurred in these new FK-comparison calls. **The old NumPy projection
helper was not called; this says nothing about its unclassified warnings.**

## Boundaries

The reference normalizes quaternions/axes and composes ideal rigid transforms
at high precision. It is not designed to reproduce the floating-point operation
sequence or bits of MuJoCo. The compiled local input model is shared, so this is
not an independent XML compiler or source-mesh converter audit. Fixed attached
cameras/no mocap are supported; unsupported modes fail closed. There is no
universal full-corpus/cross-host guarantee from this one hold population.

No production tolerance is added or accepted, no historical raw label/hash is
rewritten and no old exact gate is cleared. Actual rendering continues to consume
its own real local MuJoCo FK, not the high-precision reference output. The new
component provides the previously missing independent geometry falsifier for a
separately frozen prospective qualification experiment.

## Source and receipts

- `src/so101/camera_geometry_audit.py`
- `scripts/audit_local_camera_geometry.py`
- `tests/test_camera_geometry_audit.py`
- `DATA/outputs/local-camera-geometry-v2/audit.json` (full61-cell characterization).
- Preliminary `local-camera-geometry-v1/audit.json` remains preserved: it compares
  the same complete pose arrays but projects only the single box-cell subset.
  The v2 report explicitly expands to the full target, not a hidden failed run.

`DATA=/Library/MgardnerWeb/private/data/lego-robot-data` on native Mac.
Run CPU-only with the optional mpmath1.3.0 audit dependency installed in an OWN env:

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_camera_geometry_audit.py
PYTHONPATH=src .venv/bin/python scripts/audit_local_camera_geometry.py \
  --data "$DATA" --output outputs/local-camera-geometry-v2/audit.json
```
