# Straight lift for lessons: a trial, stopped early

State of 1 January 2027, 19:30 UTC. **No answer: far too few cases.** The coordinator stopped it because lessons are paused and would later get the planner's new lift (`helper/grasp-search`), which has to be measured again anyway. No lesson maker was switched over; lessons are lifted as before.

## The question

On the play page the planner lifts a grasped piece straight up with the hand turned as it is (`straight_rise`), so that loose pieces slide off. Lessons go straight to the last joints of the lift, which leans the hand over on the way. Would lessons gain by the straight lift: more accepted, fewer with another piece coming along?

## What was counted

The real makers, each start with both lifts. All starts were the same in both runs.

| | Starts | Accepted, today's lift | Accepted, straight lift |
| --- | --- | --- | --- |
| Places, pieces that 1 to 3 others lie partly over (`elsewhere.py`, seed 971, numbers 1 to 12) | 12 | 4 | the same 4 |
| Standing hands (`stand_mass.py`, seed 973, 2 piles) | 44 | 7 | the same 7 |

- Most starts never came to a lift: 29 of the 44 standing hands had no grasp that fits; 5 of the 12 places had no plan.
- Another piece coming along (over 80 mm): no place was refused for it, with either lift. The places that failed had failed before that (not picked up, not held) or for moving others too much. In the accepted ones another piece came at most 1.3 mm along. So these starts say nothing about the case the straight lift is made for.
- Tries at places that came to a motion: 23 and 23. "Piece was not picked up" 10 and 11, "not held" 6 and 6, "moves the others too much" 3 and 2, works 4 and 4. These differences are too small to mean anything.
- The setting did take effect: orders of the same lesson are equal up to the lift and differ from there on.

## Again

Branch `helper/lift-trial` (0317ecc1, on main 4aa5df5f, not for main as it is). It has `Arm.straight_lift`, off for lessons, which the makers' own `flowing.py` follows too.

    git worktree add /workspace/lego-lift helper/lift-trial
    bash /workspace/lego-lift/helpers/fa28182d/lift.sh place 1 60
    bash /workspace/lego-lift/helpers/fa28182d/lift.sh stand

One process each; results in `/tmp/together/lift/{place,stand}-{today,straight}/states`, paired by number, or by pile and row. `along-{today,straight}.jsonl` has for every try at a place how far another piece came along: the makers themselves report such a refusal only as a failed place. 60 places take about 80 minutes of processor time and gave about one lesson in three starts.

To get an answer, choose starts where something really lies loose on the piece. Starts with a neighbour partly over it were not enough in 12 cases.
