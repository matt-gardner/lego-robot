# Handover: corrections after the lift, loop tasks, made place lessons (helper 05e6eddd)

State of 1 January 2027, 19:40 UTC. What the single tools do is in `helpers/05e6eddd/README.md`; this page says what runs, who reads what, and what is open.

B = `/mnt/data/lego-planner-takeover` (on the Mac `/Volumes/App Storage/lego-robot/planner`), O = `B/other-commands`, L = `B/loop`.

## Set up a new container

1. Clone the repository to `/workspace/lego-tools` at branch `helper/tools-05e6eddd`.
2. `bash helpers/05e6eddd/set_up_tools.sh`, alone: it makes the Python environment `~/venvs/continue`, puts the tools into `/tmp/audit`, and makes the checkouts of `checkouts.list` and one of main (`lego-frommain`) under `/workspace`. What is in the repository always wins; an older tool of the same name goes to `/tmp/audit/replaced-TIME`. It must end with "ready". Do not use `B/results/continue-tools/set_up.sh` any more: it puts old tools and old checkouts there.
3. `python3 /tmp/audit/pushed.py` must say "all pushed". Run it before anything that goes on for hours, and after a change `pushed.py --copy helpers/05e6eddd`, commit, push.

Engines: rc6 (`f6164ab7…`) plays and answers now; the wheels are in `B/results/physics-audit/wheels`.

## What runs

**Nothing of this runs any more:** the session ended on 1 January 2027 and stopped the worker and the watcher. Its last sets, made for Matt's seven plays on the test pile `pile_1283` from other piles, all looked at: `elsewhere-place-wayin-6-a` (42: 27 places, 15 grasps; the way in pushes nothing) and `elsewhere-place-wrong-5-a` (21 places; a wrong piece in the jaws is let go first). Its state log, lists and logs are in `B/results/helper-05e6eddd/tmp-audit.tar.gz` (what lay in `/tmp/audit`; the log is `stretch-sets.txt`).

| What | Start | Code |
| --- | --- | --- |
| Loop worker: a failed place (after the lift) or push becomes a correction | `/bin/bash /tmp/audit/until.sh 22:00:00 ~/venvs/continue/bin/python /tmp/audit/loop_worker.py --processes 4 >> /tmp/audit/ret/loop-worker.log 2>&1` | rc6 plays: `lego-loop8` (`helper/loop-leave-leaning` f8a2cc8b); rc5 plays: `lego-loop5`; second try: `lego-goalturn` (`helper/goal-turn`) |
| Watcher of Matt's plays, ends when one comes | `GATHER=pile_1283 /bin/bash /tmp/audit/until.sh 22:00:00 /bin/bash /tmp/audit/matt_wait.sh [IDS IN HAND]` | tools |

Both stop by themselves at the hour given and must then be started again. `bash /tmp/audit/stop_all.sh` ends everything; the file `L/STOP` ends the worker. The worker takes plays up where its log `O/loop-held-work/log.jsonl` ends, newest first, and skips those older than 45 minutes. It may run with nothing to do.

### Answer given plays once, whatever their age, from main

One command, in a container set up as above, with the checkout of main at `/workspace/lego-frommain` (`set_up_tools.sh` makes it and brings it to the newest main each time it runs):

```
~/venvs/continue/bin/python /tmp/audit/loop_worker.py --checkout /workspace/lego-frommain --processes 4 --seconds 360 --old --only u1-7-0-1798826789 u2-16-1-1798826789
```

`--old` lifts the limit of 45 minutes, `--only` takes just these plays, `--checkout` uses that checkout for everything (no second try), and it ends by itself when they are done, also while `L/STOP` is there. It answers failed places (after the lift) and failed pushes; what is good goes to `L/answered` and `L/answered-held.jsonl` at once. To try without handing over: add `--dry --work /tmp/SOMEWHERE`. It needs the play's line in `L/plays/attempts.jsonl` and its motion; a kept state only makes it faster. `--seconds` is the most for one moment: beside GRPO and two other runs, at nice 10, it took 2 to 13 times as long as on a free machine, and the usual 120 was too short once. What goes wrong before the lift is for 21f1f7ff's worker.

**Tested on 1 January in this helper's container** (Linux arm64, `/workspace`), from main aae061c6, with `--dry`:

- 7 failed places, two of them GRPO's, 12 moments: all with the same verdict as the worker's own code (one only in the repeat on a quieter machine; beside other work it had run over 120 seconds). All 6 answers it made give the arm exactly the same orders (`from_main_same.py`).
- After `set_up_tools.sh` from a fresh clone into nothing, 5 of these 7 places again: the same verdicts, the same orders.
- Pushes: **not proven.** No failed push played in rc6 still has its motion. With four pushes of an older engine it found the wrong moments in three, but these plays do not repeat in rc6, so it made no answer. Look at the first push corrections from main before they are taught.

**Which plays were tried already:** one line a play in `O/loop-held-work/log.jsonl` (the second try in `ladder.jsonl` beside it). A play that stands there is skipped, also with `--only`; to try it again, for example with newer code, take its line out. Of GRPO's plays these stand there, all without a correction: `u1-7-0`, `u1-7-1`, `u2-16-0`, `u2-16-1`, `u3-0-0`, `u3-0-1` (each `-1798826789`). Count again with `grep '"attempt": "u' log.jsonl`.

### Only in a Linux container, not on the Mac itself

`loop_worker.py` does not run on macOS as it is, and nobody has tried it there. What stands against it, from reading the code: the engine is chosen by the checksum of its library and only the Linux wheel of rc6 is kept (`manylinux…aarch64`), the folders `/tmp/audit`, `/workspace` and `/mnt/data/...` are fixed in the tools, and the scripts use `setsid`, `date -d` and `ps --ppid`, which macOS does not have. Use an arm64 Linux container with Python 3.12 that has the data drive at `/mnt/data/lego-planner-takeover`, set up as above.

**Main or own checkouts** (fa28182d, 1 January, main 400a0719; details and the scripts to repeat the comparison: `docs/HANDOVER_START_FROM_MAIN.md`, branch `helper/start-from-main`):

1. Every later run starts from main, 400a0719 or later (5b59ec74 and after have the handover too). `checkouts.list`, `set_up_tools.sh` and the paths in `loop_worker.py` and the `*.sh` here still name the old checkouts: change them first, or give `loop_worker.py` its `--checkout`.
2. Before the first corrections of pushes, and before the second try (`lego-goalturn`) is used from main, repeat a few stored ones from main and compare them with f8a2cc8b. Compared so far: 65 corrections of places after the lift, all with exactly the same joint orders. Not compared: pushes, the second try, `held_states.py`, `play_places.py`.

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
3. Four answers of `near-list-1` have not been looked at; they are in no published set. All corrections of the loop up to round 40 have been looked at.
4. No planner move for a neighbour that comes along after the lift: 18 of 22 such plays (of 1,502) got no correction. 262ce8a1 decided not to build it now.
5. The worker has no answer where a piece is in the way at the goal, or the goal is out of reach with the piece as held.
6. Waiting for a decision: mid-stroke family (advised against), push pairs, block `attempts-21`, 250 lost/held pairs, held-out recordings planned again for evaluation only.
7. Loose code, kept but used by nothing: `helper/free-strokes-unfinished` (a further push stroke comes down 5 mm clear of other pieces; not tested), `helper/farther-unmerged`, `helper/nowaits-unmerged`.
