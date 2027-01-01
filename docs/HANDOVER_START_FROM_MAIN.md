# Handover: lesson runs start from main

State of 1 January 2027, 19:15 UTC. Beside `HANDOVER_LOOP_CORRECTIONS.md` (05e6eddd, so far on `helper/tools-05e6eddd`), whose sentence "do not start the worker from main" no longer holds.

Since 400a0719 main holds the planner of both loops and the helpers' tools (`helpers/21f1f7ff`, `helpers/05e6eddd`). **Every new lesson run starts from main at 400a0719 or later, not from a helper's branch.** Several tools name fixed checkouts (`checkouts.list`, `setup.sh`, `set_up_tools.sh`, `CODE=` in the shell scripts): point them to main first. A batch that is under way is finished with the code it began with.

## First repeat a few pushes and ladder cases

**Whoever next makes corrections of pushes, or runs the ladder, first repeats a few stored ones from main and compares them with what f8a2cc8b (`helper/loop-leave-leaning`) makes.** These were never compared. Only then start the run.

- Judge main by the old code run again on the same machine, not by the stored file: of 65 stored corrections the old code itself repeated only 56 when I first ran it; 7 came out otherwise and 2 hit a time limit.
- If an answer differs, look at the settings below first.

## What was compared

| What | Result |
| --- | --- |
| Corrections of places after the lift (05e6eddd), against f8a2cc8b | 65 of 65: same joint orders |
| Lessons before the lift (21f1f7ff), on 0646df9b against 4cb36d69 | 64 of 64 alike; 4cb36d69 had been alike with his own code |
| `elsewhere.py`, `lower_ways.py`, on 4cb36d69 against the helpers' code | 21 of 21 recordings; not repeated on the later main |
| Pushes, the ladder, `held_states.py`, `play_places.py` | **not compared**; their settings were taken from reading the code |

Again: `bash helpers/fa28182d/repeat_corrections.sh TREE OUT 65` for two checkouts, then `compare_corrections.py OUT OTHER_OUT`; and `helpers/21f1f7ff/again.py` for lessons before the lift.

## Settings in which the two loops differ

Attributes of `arm_planner.Arm`. Each script keeps what it did before the merge; no value was chosen as the better one.

| Setting | Default, used by 21f1f7ff's makers | `continue_commands.py`, `play_places.py` | `held_states.py` | Play page |
| --- | --- | --- | --- | --- |
| `lessons` | True | True | True | False |
| `near_twins`: a grasp that is nearly the twin will do | True | False | False | no effect |
| `faces`: leans are taken for a base that faces the piece | True | False | False | no effect |
| `shut_again_s`: seconds in which jaws that began to open close again | 0 | 0 | 0.2 | no effect |

A new script that makes corrections for 05e6eddd's loop must set `near_twins` and `faces` itself: the defaults are those of the other loop.
