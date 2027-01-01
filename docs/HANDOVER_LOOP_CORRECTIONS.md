# Handover: corrections after the lift, loop tasks, made place lessons (helper 05e6eddd)

State of 1 January 2027, about 19:00 UTC. What the single tools do is in `helpers/05e6eddd/README.md`; this page says what runs, who reads what, and what is open.

B = `/mnt/data/lego-planner-takeover` (on the Mac `/Volumes/App Storage/lego-robot/planner`), O = `B/other-commands`, L = `B/loop`.

## Set up a new container

1. Clone the repository to `/workspace/lego-tools` at branch `helper/tools-05e6eddd`.
2. `bash B/results/continue-tools/set_up.sh` makes the Python environment `~/venvs/continue`.
3. `bash helpers/05e6eddd/set_up_tools.sh` puts the tools into `/tmp/audit` and makes the checkouts of `checkouts.list` under `/workspace`.
4. `python3 /tmp/audit/pushed.py` must say "all pushed". Run it before anything that goes on for hours, and after a change `pushed.py --copy helpers/05e6eddd`, commit, push.

Engines: rc6 (`f6164ab7…`) plays and answers now; the wheels are in `B/results/physics-audit/wheels`.

## What runs

| What | Start | Code |
| --- | --- | --- |
| Loop worker: a failed place (after the lift) or push becomes a correction | `/bin/bash /tmp/audit/until.sh 22:00:00 ~/venvs/continue/bin/python /tmp/audit/loop_worker.py --processes 4 >> /tmp/audit/ret/loop-worker.log 2>&1` | rc6 plays: `lego-loop8` (`helper/loop-leave-leaning` f8a2cc8b); rc5 plays: `lego-loop5`; second try: `lego-goalturn` (`helper/goal-turn`) |
| Watcher of Matt's plays, ends when one comes | `GATHER=pile_1283 /bin/bash /tmp/audit/until.sh 22:00:00 /bin/bash /tmp/audit/matt_wait.sh [IDS IN HAND]` | tools |

Both stop by themselves at the hour given and must then be started again. `bash /tmp/audit/stop_all.sh` ends everything; the file `L/STOP` ends the worker. The worker takes plays up where its log `O/loop-held-work/log.jsonl` ends, newest first, and skips those older than 45 minutes. It may run with nothing to do.

**Main or own checkouts** (fa28182d, 1 January, main 400a0719; details and the scripts to repeat the comparison: `docs/HANDOVER_START_FROM_MAIN.md`, branch `helper/start-from-main`):

1. The worker that runs until 22:00 UTC and the last made batch (`wayin-6`, `wrong-5`) come from the checkouts in `checkouts.list`. No new lesson run starts on 1 January.
2. Every later run starts from main, 400a0719 or later. `checkouts.list`, `set_up_tools.sh` and the paths in `loop_worker.py` and the `*.sh` here still name the old checkouts: change them first.
3. Before the first corrections of pushes, and before the second try (`lego-goalturn`) is used from main, repeat a few stored ones from main and compare them with f8a2cc8b. Compared so far: 65 corrections of places after the lift, all with exactly the same joint orders. Not compared: pushes, the second try, `held_states.py`, `play_places.py`.

A new script must switch off the settings of the other loop itself (`near_twins`, `faces`), as the present ones do in main; that was why 7 of 21 corrections first came out differently.

The format between player, the two workers and trainer is `L/FORMAT.txt`; that file counts, no other text. 21f1f7ff answers what goes wrong before the lift, this worker what goes wrong after it. GRPO hands over tasks whose tries all failed as plays `u*` (`from_rl`, round -2); they are answered too, but never counted with the loop's plays.

## Who reads which folder

| Folder | Written by | Read by |
| --- | --- | --- |
| `L/plays` | a2941810 | both workers, counts. Motion of rounds 1 to 30 is deleted: give tools that read all plays the folder made by `plays_now.py` |
| `L/answered`, `L/answered-held.jsonl`, `L/withdrawn-held.jsonl` | this worker | the trainer's draw, at every restart; nothing there may be deleted |
| `L/tasks/*.json` | this helper | the player. A changed file is read again from its start: never rewrite one |
| `O/rl-starts-1` | this helper | recordings the tasks start from: player, GRPO, tests |
| `O/elsewhere-place-*` | this helper | lists of published sets; the lessons themselves are in `L/answered` |
| `O/aim-*`, `short-1`, `close-2`, `down-1`, `far-*`, `near-list-1`, `fell-*`, `wayin-*`, `wrong-*`, `rested-1` | this helper | linked from the published sets and from `rl-starts-1`: keep |
| `O/loop-held-work` | loop worker | the worker itself, and fa28182d (65 examples of `B/work/replay-examples.jsonl`) |
| `B/work/far-test` | this helper | a2941810's far test: 64 tasks, 46 piles, read only |
| `B/work/held-sets.json` | a2941810 | his learning check: 58 piles, no lessons there |
| `B/work/matt-queue` | the page's script, both helpers | Matt's plays; `ID.place.json` and `ID.grasp.json` close a job |
| `B/results/draw-reads-0101.tsv` | a2941810 | everything the present draw reads; look there before deleting |

**Barred piles:** `barred_piles.py`, 468 piles, from eleven lists. Nothing of them is ever taught or started. `work/matt-queue/measuring-piles.txt` holds the measuring and far-test piles among them. Piles whose name hashes to 0 modulo 5 are only asked about, never taught.

## The success check

The rule in use on the RL server since 1 January (Matt's yes): a lift counts from the height where the piece last lay with no finger on it. `helper/rc6-lift-from-rest` fdbec20e is the server's code plus this rule; main has the same since 400a0719. Counts before and after it are not one series. The loop worker's present checkout (`lego-loop8`) still has the old rule, which is the stricter one for pieces that fell.

## Make and publish lessons

`look_all.sh N WORK` draws sheets; look at every one. Then `drag_work.py WORK --do`, `work_close.py SET 0 WORK`, `loads.py`, `mass_publish.py --do SET`, `overlap.py`, and tell the trainer. Withdraw a bad lesson with a line in `L/withdrawn-held.jsonl`.

## Open points

1. Loop tasks not yet played, 16:30 UTC count: 82 ordinary, 138 far piece, 120 far goal. An hour of the loop takes 15 of each. Both lists the far ones came from are used up. Two runs of `place_tasks.py` (`11 100 40` and `13 100 25`) were stopped before they wrote anything.
2. Aiming lessons (`elsewhere-place-aim-1-a`, `-b`): no effect shown. Places let go more than 10 mm off the goal since step 1,250: 1 of 12 near, 3 of 5 far; about 100 are needed. Before: 66 of 342 near, 25 of 59 far (rounds 12 to 31).
3. Four corrections of round 40 and four answers of `near-list-1` have not been looked at.
4. No planner move for a neighbour that comes along after the lift: 18 of 22 such plays (of 1,502) got no correction. 262ce8a1 decided not to build it now.
5. The worker has no answer where a piece is in the way at the goal, or the goal is out of reach with the piece as held.
6. Waiting for a decision: mid-stroke family (advised against), push pairs, block `attempts-21`, 250 lost/held pairs, held-out recordings planned again for evaluation only.
7. `O/crowd-2` has no known owner and no reader.
8. Loose code, kept but used by nothing: `helper/free-strokes-unfinished` (a further push stroke comes down 5 mm clear of other pieces; not tested), `helper/farther-unmerged`, `helper/nowaits-unmerged`.
