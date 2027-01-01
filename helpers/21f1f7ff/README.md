# Running the loop worker and the lesson makers

Shell and Python glue around `experiments/planner_takeover`. The scripts use fixed paths:

- `/tmp/planner`: these files, and two worktrees of this repository.
  - `loop-live`: `loop_worker.py`, `lower_ways.py` (branch `helper/rc6-loop`).
  - `sight-live10`: `stand_mass.py`, `elsewhere.py` of the makers (branch `helper/sight-sets`).
  - `loop-run` is the worktree for editing; pictures, `give.sh` and the replacing scripts run from it.
- `/mnt/data/lego-planner-takeover` (E): data, recordings, the loop's folders. The physics engine is unpacked from there by `demo_recorder.py`, by its checksum.
- `/home/claude/venv-planner`: Python 3.12 with the packages in `requirements.txt`.

`setup.sh LOOP_COMMIT MAKERS_COMMIT` copies the files and makes the three worktrees. It never replaces a file or worktree that is there already.

## What runs for hours

    NICE=0 bash /tmp/planner/loop-worker.sh run --processes 5 --no-mass >> /tmp/planner/loop-worker.log 2>&1
    bash /tmp/planner/makers22.sh sets 13:01 22:00 >> /tmp/planner/makers-sets.log 2>&1     # UTC; 1 process, distance sets
    bash /tmp/planner/makers22.sh mass 13:01 22:00 >> /tmp/planner/makers-mass.log 2>&1     # 2 processes, one hand a piece
    bash /tmp/planner/far-empty3.sh 551 601 1 22:00 >> /tmp/planner/far-empty.log 2>&1      # 1 process, far hands after an empty closing
    /home/claude/venv-planner/bin/python /tmp/planner/memory.py SECONDS /tmp/planner/memory.log

The worker stops the makers while plays wait (`loop_worker.py`, `Others`). Mass singles and hands after an empty closing are taken over by the worker. Distance sets are handed over by hand:

    nice -n 15 bash sets.sh      # list, audit, rulers, pack
    bash give.sh [--try]         # hand whole sets over
    /home/claude/venv-planner/bin/python sight_pairs.py

## The other files

- `stand-mass.sh`: starts one run of `stand_mass.py`; `tasks_used.py`: pieces ordered by the loop's tasks, left alone by the makers; `peeled_share.py`, `peeled_singles.py` (used by `makers22b.sh`, the mass makers since 16:30Z of 1 January): limits for piles with pieces laid aside.
- `sight_list.py`, `sight_audit.py`, `sight_rulers.py`, `along.py`, `sight_pack.py`, `give_sets.py`: the steps of `sets.sh` and `give.sh`. `axes.sh` is only the template of the environment for `sets.sh`.
- `lower15.sh`, `replace-low.sh`, `replace-places.sh` with `replace_low.py`, `replace_places.py`: exchange taught long ways for lower ones.
- `round.py r00NN`, `watch.sh r00NN ...`, `far_count.py`, `faraway.py`: figures. `wd.py`: withdraws lessons on test piles of Matt's plays. `close.sh`: closes a set for good.
- `banned-any-size.txt`: piles that are never taught, 734 since 1 January 2027, 16:22Z. `banned.py` makes it anew, with the test piles of Matt's plays, of the distance sets and of the far test, and keeps all that is in the list beside it. (It also lists ask-only piles from pile_5001 on, which the code refuses anyway.) The worker reads it when it starts, each maker at the start of each of its passes, `give.sh` each time.

Until both branches are merged, `loop-live` has no `rulers.py`; `setup.sh` therefore copies it from the makers' commit to `/tmp/planner`.
