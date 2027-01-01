# Handover: lessons before the lift (21f1f7ff)

1 January 2027, 19:15 UTC. The lessons are paused and this helper has ended; nothing of it runs any more. Its tools are in `helpers/21f1f7ff/` (README there), the code they use in `experiments/planner_takeover/`. `E` is `/mnt/data/lego-planner-takeover`.

## Answers to RL starts on which all tries failed

    python helpers/21f1f7ff/answer_rl.py --attempts NAME ...      # or @FILE; plays of any age from E/loop/plays; once, then it ends
    python helpers/21f1f7ff/answer_rl.py --list                   # what is open among all plays named u...

- It needs Linux on ARM with Python 3.12 and `/mnt/data`, such as a helper's container. It does not run on the Mac itself: the engine build rc6 (`f6164ab7...`, unpacked from `E/data/engine`) is a Linux one. Packages: `uv venv --python 3.12 VENV && uv pip install --python VENV/bin/python -r helpers/21f1f7ff/requirements.txt`. Nothing else has to be set.
- Tested in the container of 21f1f7ff only, with a fresh clone and a fresh environment: `--attempts u1-7-0-1798826789 u2-16-1-1798826789` into an empty copy of the loop's folder gave two lessons each, in 54 s and 11 s, with the very ids the standing worker had given: pile_0706 `traj_54832822958d78cac227`, `traj_72791ad0112429f712dc`; pile_0184 `traj_f5e94144a22d4fae7fa0`, `traj_15f90e57f51e8b81323e`. To repeat this without handing anything over: `--again --try OUT --attempts ...`.
- **What was asked already**: `E/loop/rl-answers.jsonl`, one line a play with what was given and what became of every moment. Plays named there are passed over. What the audit refused is in `E/work/loop-worker/left-out.jsonl`.
- Lessons go to `E/loop/answered/trajectories` and `E/loop/answered.jsonl` as from the standing worker: same audit, at most two a play. A pile and piece may have the usual four and two more; plays whose names begin with `u` and a number count as RL plays, and their lines say `from_rl` and `beyond_the_usual`.
- Open at the end: none. All four RL plays handed over so far (u1-7-0, u1-7-1, u2-16-0, u2-16-1) are answered, with 7 lessons.

## State of the lessons

| What | Count |
| --- | --- |
| Lines in `loop/answered.jsonl` | 18,137 |
| Withdrawn (`loop/withdrawn.jsonl`) | 318 |
| Alive | 17,819 |
| of these in distance sets | 5,500 in 1,393 sets; 1,015 sets show two studs or tubes at every distance; 400 pairs |
| Like piece beside the told one | 142: 128 hands at the piece (`-stand701-`), 14 with the jaws shut on the other or on both |

Every line has its files, and no finished folder is without a line in one of the two lists. Nobody changes these files now but `answer_rl.py` and, for `answered-held.jsonl`, 05e6eddd.

## Folders

- `E/loop`: plays, answers, lists; format in `FORMAT.txt`.
- `E/work/stand-mass/seed-*`, `E/work/sight-sets/seed-*`: what the makers made, with `states/` telling every try. A later run reads `states/` so as not to take a piece twice.
- `E/work/sight-sets/EVALUATION-ONLY-*`: 28 distance sets held back for measuring. Never teach them.
- `E/work/flush/states`: 204 scenes at rest with a like piece beside the told one. `E/work/unpiled`, `E/work/far`: scenes by fa28182d.
- `E/work/loop-worker`: counts, `looked/` (what was seen in every play), `left-out.jsonl`, `made/` (refused answers; `refused.py --do` clears them).
- `E/work/matt-queue`: jobs from Matt's plays. **Nobody works them off now**; the standing worker did. Its test piles and `measuring-piles.txt` are never taught.
- Never taught: `helpers/21f1f7ff/banned-any-size.txt` (734 piles), made anew by `banned.py`; the code bars reserved, guard and ask-only piles by itself.

## Starting the rest again

Only if lessons are wanted again. `bash helpers/21f1f7ff/setup.sh COMMIT` (a commit of main) puts the scripts into `/tmp/planner`; the README gives the command of each: standing worker, makers, far hands. The Python environment is expected at `/home/claude/venv-planner`. Distance sets: `sets.sh` (list, audit, rulers, pack), then `give.sh`. Scenes with a like piece: `flush-states.sh`, `flush-go.sh`, `give-flush.sh`. Two versions of the planner are compared with `again.py` and `again-list.txt`. Never run `answer_rl.py` beside the standing worker.

## Open points

- Like pieces side by side: 44 of 204 scenes were done for jaws shut on the wrong piece, none for whole grasps from rest (3 tried, 2 good). `flush-go.sh` goes on where it stopped.
- Of Matt's wishes of 1 January: "the grip that I used there should be in the search space of the planner" (to the coordinator, 17:46 UTC) has not been looked into here.
- With the grasp 95 mm and more from the camera the policy still closed too short of the piece in 22% of cases (a2941810's measure, 1 January); the distance sets are for that. Whether they helped is not shown.
- One distance set, pile_0516-423-p116, was held back as long as its piece was an unplayed task.
- Old study code that was in no branch: `helper/archive-21f1f7ff-crowd-24`, `-else-fast`, `-else-run`, `-side-code-3`. Not needed for anything above.
