# S1750: less crowded closed-jaw PUSH of 3460 (body 78)

**Result:** a single 25 mm stroke against the exposed lower end of a 27° tilted plate, 18 mm to the side of its center. The gripper command was −0.17453 rad for all 6,200 controls. Every one of the 1,155 native arm–part contact entries was with the named target; the first was at 5.98 s and the only contacting link was the moving jaw (5). The other pieces moved through pile interactions, not additional direct arm hits.

The declared goal for the original AABB center tracked in the rigid part frame was `(0.24686405552687476, 0.022797405910598045)` m. Its actual final XY was `(0.24900094241490903, 0.029681989343909528)` m: **21.16 mm horizontal motion, 7.21 mm from goal**, within the pre-existing 8 mm rule. The part tipped by 21.93°; no orientation goal was specified. Six neighbors ended more than 1 mm away, worst 12.61 mm, versus 22 neighbors/37.08 mm on the earlier tile push. Final/peak disturbance is a metric, not a gate.

**Verification:** all 373 recorded frames exactly reproduced, including body position, orientation, joints and link frames. Whole-system excess −7,620.214 µJ; push-phase −7,577.828 µJ. **Zero** 100 ms bins exceeded +1 µJ; largest +0.000014 µJ on retract. Maximum non-target speed 0.0748 m/s (body 69, push); projection work zero, part-pair check passed. The strict floating-point bound on per-body static work did **not** pass (worst +0.94847 µJ). Thus window-/speed-clean with a retained component diagnostic, not unconditionally clean. No solver change or threshold relaxation.

**Review:** `/mnt/dockyard/lego-robot-data/outputs/dense-four-s1750/clean-push-followup/p78/push-dual.mp4` shows fixed side and overhead views; red/magenta is the target, green ring is the 8 mm XY goal tolerance, not a hindsight orientation. `push.npz`, `push.verify.json`, `push.goal_audit.json`, `push.motion.json`, `record.log`, and `plan.json` reside beside it. Original PUSH and review clips were preserved; no overnight-shard files were written.

**Reproduce** using the fixed wheel, robot, 2 ms profile and PILE in S1750_COMMANDS.md. In a new output directory:

```sh
TARGET=78 PILE_DIR_DEG=210 LOCAL_OFF_MM=18 RAD_M=.225 GOAL_SHIFT_MM=14 STROKE_MM=25 python s1750_clean_push.py "$NEW_DIR" --run
python s1750_verify.py "$NEW_DIR/push.npz"
python s1750_motion.py "$NEW_DIR/push.npz"
python s1750_goal_audit.py "$NEW_DIR/push.npz"
```

Preflight estimated the leading toe from the measured closed-jaw hulls and checked full link collision volumes against sampled neighbor surfaces. Of three IK-feasible headings, two showed collisions with bodies 39 or 87. The selected heading had no sampled intersections. This is a feasibility screen, not proof: the native live contact receipt confirms which bodies were actually hit.
