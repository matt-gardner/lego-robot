# Four commands from independent resets of accepted dense seed 1750

The shared result directory is `/mnt/dockyard/lego-robot-data/outputs/dense-four-s1750`. `identity.json` pins the accepted entry and four gates, wheel, loaded binary, measured actuator settings and jaw hulls. This is one 92-part seed, not a collection. Renders use MuJoCo FK/camlight/rasterization only, never dynamics.

From `rust/legophys/grasp/pile_pick` on `helper/dense-four/new-pile`, start with an isolated CPython 3.12 aarch64 venv. Install the explicit `legophys-0.6.18-cp312-cp312-manylinux_2_39_aarch64.whl` from `/mnt/dockyard/lego-robot/outputs/exact-release-ec70a6fd/wheels/`, plus NumPy, SciPy, Pillow, MuJoCo, imageio-ffmpeg. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`, `EGL_PLATFORM=surfaceless`.

```sh
export PILE=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0616-list26/batch_1750-1789/seed_01750/pile_0001
export ROBOT_FILE=/mnt/dockyard/lego-robot-data/outputs/dense-pick/scan/robot-6d84c235.json
export LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 ARM_DT=0.002 JAW_BAND_RULE=swept OPEN_FRAC=0.3
# Set FRESH to a new empty directory (do not overwrite the retained outcomes).
CMD=view TARGET=39 python s1750_radial.py "$FRESH/view39hold.npz"
TARGET=87 python edge_pinch.py "$FRESH/edge87.json"
GRASP_ONLY=1 python bs_run.py "$FRESH/edge87.json" "$FRESH/grasp87.npz"
CMD=place TARGET=84 R_TARGET=0.235 python s1750_radial.py "$FRESH/place84vertical.npz"
CMD=push TARGET=50 DIR_DEG=90 DIST_MM=27 TIP_BELOW_MM=7 python s1750_radial.py "$FRESH/push50.npz"
```

All coordinates are explicitly recorded; the radial driver stores the round-trippable pile yaw and translation used by the engine (the inverse transform is the physical movable base pose). Each recording contains per-tick controls, phases, observations, target part index, goal and the result/environment. `s1750_verify.py` starts a fresh world and compares every recorded body position/quaternion, arm joint and link pose. Its `energy_whole` is the canonical untagged aggregate WorkEnergy accounting; report phase totals and all disjoint 100 ms bins above +1 µJ as well as the largest bin. `s1750_motion.py` measures realized displacement in mm; for GRASP it additionally checks jaw-relative drift through the last observation; for PUSH it checks the gripper control for the entire recording.

`python s1750_clip.py recording.npz` makes a real-time 10 fps clip and phase strip. `CLIP_CAM` overrides the external free camera. VIEW shows the external and actual wrist frames together (updated each frame). `python s1750_test_view_end.py view39hold.npz` additionally renders all 30 held wrist frames at 640×480 from the recorded poses, verifies target visibility via the target-body segmentation, and saves the real terminal RGB frame. This regression must fail on retained `view39b.npz`: that obsolete demonstration returns home.

Non-selected attempts were preserved. `place78.npz` did not lift the tilted long plate, `view39.log` found no camera pose at the first base, and the original plate Cartesian transport `place87arc.log` did not pass IK. `push43.npz` is not the selected PUSH (large tilt and disturbance). Baseline uncovered-target scan and supplemental high-shift searches on 84/78 were stopped when targeted planning was more useful; those geometry-only jobs did not emit trajectories. `s1750_checkpoint.py` / `s1750_edge_transfer.py` document the alternative plate-transfer experiment. It carried the large plate but flipped it on release, missing the prescribed goal by 74.58 mm (`place87joint2.npz` and `.mp4`); this is a negative, not a PLACE. An earlier diagnostic `place87joint.log` stopped before continuation because the snapshot restore result had not been assigned. The four selected trajectories do **not** rely on a continued snapshot or modified solver.
