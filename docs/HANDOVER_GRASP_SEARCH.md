# Handover: the play page's search for a grip

State of 1 January 2027, 22:40 UTC. Branch `helper/grasp-search-general`; its first part is on main as e48e3980.

## What the planner does when asked to grasp or place

`Table._goings` in `play/table.py` goes through these steps until one try works. All of it is for `Arm.lessons = False`; makers of training data are not touched.

1. If the hand stands within 2 cm of the piece: hands near it (`any_grasps.near_hand`).
2. The usual grasps, then finer ones where the piece is exposed (`all_grasps.exposed_first`).
3. **Hands from anywhere** (`any_grasps.any_hand`), first without shoving, then by 4 mm.
4. The listed grasps that shove (`SHOVES`), at most 6 failures.
5. Hands from anywhere that shove by 10 mm, then up to 8 more of each kind.

`any_hand` draws 12,000 hands at every lean and turn, drops those without room for the fingers, and orders the rest by how much pad height is on the piece and how squarely its surface faces the jaws. Nearer hands come first among equals; hands like those that failed come later.

Two further changes carry most of the gain:

- `grasp_continuation.way_in`: straight in along the fingers, from above if the direct way is blocked. Before it, hands that hold got "no free way".
- `Continuation.rise_free`: the lift goes on, up to 10 cm more, until the jaws alone carry the piece. A long plate held at one end is not free at 5 cm.

A try also ends after 0.25 s of lift without touch (`watch_piece`). In 24 lifts that worked the longest gap was 0.04 s.

## Results

"Before" is 4aa5df5f without its rule "close here and hope".

| | Before | e48e3980 | This branch |
| --- | --- | --- | --- |
| 60 pieces in 12 crowded piles, found in 120 s each | 37 | 43 | 45 |
| of these missed although a hand is known to hold | 7 | 2 | 2 |
| cut off by the 120 s and not found | 0 | 11 | 6 |
| planner seconds for all 60 | 2176 | 2730 | 2417 |
| 64 earlier starts of Matt's | 54 | 58 | 58 |

- No piece or start found before is lost in this branch.
- Seconds in the table were not measured side by side. In turn on 10 starts: e48e3980 252 s, this branch 288 s. All of that is one start, `1de0` (41 -> 90 s), where a hand that shoves by 10 mm wins and now comes later. The other nine: 211 against 198 s.
- With up to 600 s, e48e3980 finds 2 of its 11 cut-off pieces; the other 9 stay unfound.
- Lessons: 24 of 24 starts give bit-identical joint orders on main and here, 13 of them with motion. Hands that already touch or hold the piece were not compared.

## Open

- **Matt's 8 x 24 plate (pile_1283, piece 69) is not found** (it is since `HANDOVER_SHAKE_OFF.md`): 32 tries in 420 s. Five pieces lie partly on it. Most failures are "another piece came along" (more than 8 cm, `planner.CARRIED_ALONG`, the verdict's own limit) or "not picked up". For a mere grasp 15 of 100 hands close to his hold it in the simple test, 4 of 60 random ones.
- **Order by how little others move: tried on paper, left out.** Room round the grip tells somewhat whether others move (AUC 0.79, but only 18 such hands). Adding it to the order made "holds and leaves others alone" worse at every weight tried (0.83 without; `weigh.py`). More hands with outcomes are needed, or the calmest of several that work.
- **Time**: 59-74% is physics of tries that fail. Two tries at once in two processes was not looked at.
- `pile_0032` 101 and `pile_1269` 134: a hand is known to hold them, the planner does not find one.

## Measuring again

Tools and data are in `helpers/cde2c47a`; paths in them point to `/tmp/audit` and must be changed.

- `scripts/find_missed_grasps.py WORKSPACE OUT.jsonl --again helpers/cde2c47a/before-0.jsonl` (and `before-1.jsonl`): the same 60 pieces. Then `compare_counts.py BEFORE... -- AFTER...`.
- "No hand known" does not mean that there is none: the random hands miss some that the planner finds.
- `lessons_same.py` on two checkouts; `matt_cases.py`; `where_time.py` and `try_facts.py` for the time and outcome of every try.
- `facts.jsonl`: 109 random hands with outcomes, from piles outside the 60. Only these may be used to tune the order.
- Evaluation only: nothing here is training data.
- Ask `finger_room.room` in blocks: all hands at once on a large plate took more than 6 GB.
- `tests/test_play.py::test_an_attempt_runs_is_judged_and_kept` needs `cv2`.
