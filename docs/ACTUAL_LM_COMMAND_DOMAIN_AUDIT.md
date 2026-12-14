# Read-only actual-LM command-domain / candidate-diversity audit

Audit artifacts (outside all immutable source/candidate revisions):
`/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/command-domain-audit-v1/`.

- `audit.py` SHA `fc0520333c835fb4f7d483c5e455cfea84a13bd2411a26ca4784b092ae91ac2d`.
- `evidence.json` SHA `06d1b5c4debc9026531d2c786ed05c6b6652e7bcced254a1a55468254892325b`.
- Inputs: exact scope inventory001 SHA41f660… and wrist candidate002 JSON SHA f6cbac…; full SHAs checked by the script.
- Repeated execution reproduced the exact audit JSON. No source/mask/grade/label mutation, normalization fit, training, rendering, collection, native restore or dynamics; `mj_step` is forbidden. Files0644/directory0755.

## Results

All445 original actual-teacher action intervals have the exact six-joint order declared by their source model/mapping and `radian` command units. **Zero commanded joint-limit violations** in001/002/003/004, reporting even strict floating excesses rather than clipping or hiding tiny values. Full per-joint model limits, min/max/range, distinct-vector counts, pre-state ranges and pre-measured-q versus upcoming-target maxima are retained in the JSON. The latter is not a tracking-error score: it includes intentional movement and blocked-jaw behavior, and must not replace commanded targets with measured encoders.

There are389 exact distinct interpolated six-joint target vectors across445 source intervals. Those are **not389 independent tasks, successful examples or eligible supervision**. All negatives and other-scope intervals remain outside the corrected-HOLD mask. There are still only3 independent families and only one corrected-HOLD candidate window.

Within the12 candidate corrected-HOLD intervals, there is exactly **one** absolute target vector:

`[0.004374236335381018, 0.16020727410259278, 0.22716157928425557, 1.1904414452026104, 1.6232624125729602, 0.009999999999999981]` rad.

Command peak-to-peak range is exactlyzero in all six coordinates. This is correct semantic HOLD, but intentionally provides **no varied action-target supervision**. Do not describe it as a diverse approach/closure/transport corpus or infer full control learning.

The13 endpoint measured states are distinct. Over the complete1.2s candidate window, target body origin moves at most12.9926µm from its initial endpoint; camera-position component ranges are roughly5.91µm X /0.027µm Y /6.10µm Z. Projected target center UV ranges are only6.5941e-8 /1.4413e-8 normalized. These tiny ranges support the observed near-identical bounded proof images, not augmentation or cross-scene diversity. No normalization statistics were fit from these values, including held-out-source descriptive ranges.

**Time-scope distinction:** these complete-window endpoint ranges include the first0.2s residual settlement after lift022. They are not the native observer's final-one-second accumulated surface path27.159nm. Different windows/metrics must not be substituted for each other. Original observer and full1.2s candidate remain unchanged.

Corrected-HOLD eligibility remains TRAIN12 intervals / VAL0, readiness=false. The audit makes the narrow candidate's usefulness and limitation explicit; it does not broaden masks to obtain more varied actions or authorize a new scene/collection. Next coverage expansion requires the coordinator's separately scoped assignment.
