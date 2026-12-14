# NEW local-R3 adapter narrowed to explicit FK/position stages — all28 MATCH

The earlier19f5b89/3307ba0/96fa6ab producer DID call full `mj_forward` without
stepping dynamics. Its preserved actual22/28 source/receipts remain valid in that
reported scope. This refinement does not retroactively call those runs FK-only,
rewrite their rows, or clear any old gate.

## Exact source change

NEW `apply_portable_state` now calls public `mj_kinematics` followed by
`mj_fwdPosition`, not full `mj_forward`. Complete staged source-qpos validation
and all numeric projection/uncertainty/provenance logic remain unchanged.
A diagnostic AST proof against preserved96fa6ab replaces only those two calls
back with the original call and reconstructs the ENTIRE original module AST.

Preserved module SHA bf9e809909b720951163571bfe130e48eda1fd5fbe4b2cfd614114fe8c39303d.
NEW module SHA 3a085f67939e3b6167fcd77a9ad22ad378de5487e19ed5f6ecd3687256de6b44.
The separately published R3 component/helper is unchanged.

## Full28-state/control proof, not an assumed equivalence

`compare_local_sensor_FK_stages.py` retains all real four-command states, all13
original hold states and all three analytic controls. No favorable replacement.
RuntimeWarning-as-error applies. Process-local public API tripwires are restored
on exit and modify no installed/shared library or configuration.

NEW portable captures call:

| Public API | Calls |
|---|---:|
| mj_kinematics | 28 |
| mj_fwdPosition | 28 |
| mj_forward / mj_forwardSkip | 0 /0 |
| mj_step / mj_step1 / mj_step2 | 0 /0 /0 |
| mj_fwdVelocity / Actuation / Acceleration / Constraint | 0 /0 /0 /0 |

A SEPARATE diagnostic baseline deliberately calls full `mj_forward`28 times,
clearly counted outside NEW-capture tripwires. It uses the SAME static models
and original assigned portable qpos, never NEW/foreign derived FK as operands.
Both sides' raw dtype/shape/bytes are retained for all eight arrays:
qpos,xpos,xquat,xipos,cam_xpos,cam_xmat,geom_xpos,geom_xmat.

-224/224 direct raw-array comparisons MATCH exactly, including signed zeros.
-All224 NEW binding hashes also match the preserved full-forward baseline.
-All28 NEW canonical row byte strings match both the fresh diagnostic baseline
  AND the preserved28-row full-forward artifact.
-Differences retained:zero. NEW row file SHA is exactly the preserved value:
 `be2578181a4c36d3c223a173c991088e4f8de957aba2f59f6b1a2648915291c3`.
-Raw private array evidence SHA:
 `c9176fa74867e5a214154b9cd883e6676a9d0a0ca1c722131a4c370b1a845e62`.
-RuntimeWarning events:zero. GPU/model/optimizer/native dynamics steps:zero.

The public position stage can perform its documented position/collision/
constraint-preparation work. This is not a native-kernel trace or a claim that
all internal geometric work was removed; it avoids requesting unused public
velocity/actuation/acceleration/constraint-solve pipelines in NEW capture.

## Costs and boundaries

Observed NEW full state mapping+FK+sensor means: VIEW1.180ms,GRASP11.819ms,
PLACE10.754ms,PUSH10.677ms,original13 hold10.699ms. Synthetic controls~.195-.232ms
are separate, not pooled into a speedup. Timers include the two small public API
counting wrappers. No controlled training throughput/net old12.48% claim follows.

Every row remains private renderer/qualification metadata only. Target origin/
COM/cameraXYZ/bboxes do not become learned actor features or dynamic command
oracles. No actual actor/model boundary is probed. Visibility stays UNRESOLVED;
near/image-boundary membership staysNone. No schema/label/gate/admission adoption.

## Recovery

`DATA/outputs/live-wrist-local-R3-FK-only28-v1/` contains source bundle/archive,
`comparison.json`, all28 NEW rows, raw eight-array evidence for BOTH pipelines,
CPU test log and this report. The full-forward baseline directory is preserved.
No old artifact is modified. Nineteen sensor CPU tests pass, including the public
stage tripwires and unchanged analytic/provenance/boundary tests.

`DATA=/Library/MgardnerWeb/private/data/lego-robot-data` on native Mac.
The pending extended GPU protocol must use this NEW narrow adapter and be
source/population-frozen before any new GPU work. No new GPU was run here.
