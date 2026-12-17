# SO-101 pick-and-place from an accepted production pile (legophys 0.6.14)

Native legophys dynamics only. MuJoCo is used only to pose and rasterize the arm's visual meshes in `pp_render.py`.

## Why the engine "refused" the arm plus a new pile, and the workaround

- The arm exists only in `World.from_compiled(xml, description)` worlds. There is no API to attach an arm to a
  restored `world.snapshot` or to a `from_catalog_part` world.
- v13-rim piles need a static tray rim (4 boxes). On 0.6.14, `add_static_box` and `add_static_catalog_part` raise
  `ValueError: add_static_box requires a catalog world (from_catalog_part)` on compiled worlds. The guard is
  `self.parts.is_empty()` in `src/pile/python.rs`. In addition, `rebuild_table()` would have replaced the compiled
  `fixed` compound with the benchmark cuboid.
- Workaround, with no engine change (`pile_pick.build`): append the rim boxes to the robot file's
  `description["fixed"]` as kind `"box"` geoms. The table plane stays the same (z = -0.003). Then add every pile part
  from `pile.json` final poses (sha-checked manifests, zero velocity), with the pile and rim shifted
  `OFFX = +0.22 m` into the arm's reach.
- A has a proper engine fix (static boxes on compiled worlds, base fixed compound preserved) on
  `helper/physics-a/static-box-compiled @8502695`.

## Known fidelity gap: the arm-world pile path

In arm worlds, the pile goes through the arm-coupled branch of `advance_scene`. That branch has:
- no substeps;
- a 24-sweep cap;
- no rolling-resistance rows;
- no CC1.

Measured with `creep_ctrl.py` (no arm motion, 12 s):

| World | dt | Result |
|---|---|---|
| catalog world | 2 ms | still (max 0.005 mm) |
| compiled world | 0.5 ms | the r = 1 mm rod 2705 rolls 3.4 mm / 163 deg |
| compiled world | 2 ms | pile collapses (43 mm) |

A is unifying the paths on `helper/physics-a/arm-pile-unify`. Until then, use dt 0.5 ms (the robot file default).

## Files

- `pile_pick.py`: world build; `survey` mode lists exposed reachable targets (sampled collision points).
- `pp_record.py`: the pick-and-place, using A's `SmoothServo`. Every phase is minimum-jerk; a vendored copy is in
  `smooth_servo.py`. Grasp geometry follows `grasp_stress.py`. The place descent stops on table contact. Records
  30 fps poses, arm contacts per frame, the per-tick command log and the result.
  - Env: `PILE`, `TARGET`, `GOAL=x,y`, `OPEN_FRAC`, `HEADING_IDX`, `ARM_DT`, `SAVE_AT_CLOSE`.
- `pp_analyze.py`: grasp slip in the gripper frame and neighbour motion per phase.
- `pp_render.py` + `pp_apng.py`: video (magenta = target, green = goal).
- `pp_bench.py` + `scale.sh`: live-RL speed. Replays the recorded commands with control + step only; single thread
  per process; N processes in parallel.
- `creep_ctrl.py`, `wake_ctrl.py`: controls for the arm-world pile path.

## The run in the review video

```
PILE=.../batch_1430-1469/seed_01445/pile_0001 TARGET=96 GOAL=0.17,-0.14 OPEN_FRAC=0.3 HEADING_IDX=0 python pp_record.py runF.npz
MUJOCO_GL=egl python pp_render.py runF.npz raw --size 800x600 --cam 0.19,-0.05,0.03,0.46,200,-35
python3 pp_apng.py raw pile_pick_place.png --speed 2
```

`OPEN_FRAC=0.3` (rather than 0.55) is required: with the wider opening, the moving jaw's arc clips the neighbouring
6934 at t = 4.8 s, and 68 parts shift by up to 2 mm.
