# Grasp-first plate 87 PLACE pilot — retained near miss, not a positive

One dynamics pilot extends all 5,550 controls/334 observations of the successful `grasp87.npz` (s1750 part `48288p03`). The arm carried the plate ~213 mm and lowered one edge first; no regrasp. `selected.json` was frozen before carry: body-origin goal (356.470028, −196.911547) mm, original broad local −Z face on the table and +Z within 5° of world up, yaw unconstrained. Existing plate-pilot gate: ≤8 mm XY, cleared jaws, stable table rest. This landing did not retarget during the carry or release.

**After withdrawal:** actual origin (348.523496, −201.536250) mm, **9.194305 mm XY error**, **0.003759° tilt**. Down-face, release, stability passed; XY failed by **1.194305 mm**. The target had table support, no arm contacts, and zero observed displacement in the 45 contiguous final rest observations (22.8–24.268 s; final engine score at 24.28 s after 1.5 s rest). Before opening, measured low-edge gap was 0.004829 mm; no table contact was reported yet, so it is near-touch, not positively supported at release onset. Actual arm/table clearance was 36.57 mm. Two neighbors ended >1 mm displaced, largest 6.44 mm. Previous `place87joint2.npz` is independently retained as a 74.58 mm / 162.41° miss; this is not the successful brick-84 PLACE. No second pilot, suffix work-ledger audit, or fresh full-trajectory replay was run.

## Artifacts and reproduction

Shared directory `/mnt/dockyard/lego-robot-data/outputs/dense-four-s1750/grasp-first-87-pilot/`: `selected.json`, `pilot.log`, `place87.npz`, `outcome.json`, `place87.mp4`, `place87.strip.jpg`, `terminal-audit.json`. The offline audit confirms the original commands, phase arrays, sampled times, joints, all body/link poses, and contacts are unchanged throughout the prefix. For terminal stability use `terminal-audit.json`; the general `place87.motion.json` groups all `rest` frames, which mixes disjoint prefix and suffix rest phases.

Use the explicit 0.6.18 wheel, robot SHA, pile/environment and cp312-aarch64 venv from `S1750_COMMANDS.md`; set `O=/mnt/dockyard/lego-robot-data/outputs/dense-four-s1750`. Source GRASP SHA-256 `70df61137208c1ece56a0bcdabb7e572e052994269cbb399ae4f381292577835`; its verified `grasp87.postlift.snapshot` is available under `O`. If reproducing separately, without overwriting existing results, specify an empty non-existing `S1750_PILOT_DIR` in a new directory. From `rust/legophys/grasp/pile_pick`:

```sh
export S1750_PILOT_DIR=/tmp/fresh-plate87-pilot
python -u s1750_landing.py plan
# Inspect the frozen goal and declared face in selected.json before proceeding.
timeout 540 python -u s1750_landing.py run
python s1750_landing_audit.py
```

The pilot selection SHA-256 is `2542fa4a5a68f5f04e76f691027fac84e71d486476d7b4f4d55ea085b2395e1b`; recording SHA-256 `16cc5c99462c58f0a18e0323a161e6dcb1d40f84799231465f5e37b70db7ce68`. Runbook commands are provided for reproducibility only, not a request for repeat generation.
