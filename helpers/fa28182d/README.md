# Tools of helper fa28182d: does a changed planner still answer the same?

One-off comparisons, kept so that they can be repeated. All read `/mnt/data/lego-planner-takeover` and write only where told. What was compared so far: `docs/HANDOVER_START_FROM_MAIN.md`.

| File | What it does |
| --- | --- |
| `repeat_corrections.sh`, `compare_corrections.py` | 65 stored corrections after the lift, planned again by two checkouts; are the joint orders equal? |
| `repeat_makers.sh TREE NAME` | the makers `elsewhere.py` and `lower_ways.py` with the same arguments in any checkout; `repeat_makers_parents.txt` belongs to it. It reads two frozen lists of banned piles in `/tmp/together` (`banned-688.txt`, `banned-734.txt`): put there copies of `work/banned-any-size.txt`, the same for both checkouts, or the makers choose other piles. It also looks for the parents list in `/tmp/together/parents.txt` |
| `page_ways.py OUT SRC JOBS.json FROM STEP` | every way the play page's planner of the checkout SRC tries from given starts, with a checksum of its orders. `page_ways_starts.json`: 11 such starts |
| `loop_ways.py OUT SRC FROM STEP` | the same for the loops' planner, from moments of training recordings |
| `wide_hands.py` | does `finger_room` refuse hands that `fit` would take? 41,472 random hands, leans from -88 to +45 degrees: none. But after another `arm.shover` the same option list gets the old answers: 2,169 of 8,045 refusals were wrong |

Lessons before the lift: `helpers/21f1f7ff/again.py`. The straight lift for lessons: `docs/STRAIGHT_LIFT_TRIAL.md`.
