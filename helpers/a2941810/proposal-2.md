# Round two, revised proposal (Dec 25, 08:20 PST). Nothing starts without Matt's yes.

**In one sentence:** 1,000 more training steps from round one's weights, with about three times the corrections and one small input that shows how the piece lies between the jaws.

## What the night showed
- Round one goes to the told piece but hardly finishes: old test 24 of 106 (k: 45), wide grasps, places and pushes 4 of 256, views 47 of 79 (k: 14).
- Near the piece or goal it plans only 7-8% of the planner's way in the 0.5 s that are carried out.
- It never turns the hand by how the piece lies. The turn can be read from the box, but not from anything inside the model.
- Place is known inside the model (4 mm at goals) and not acted on.

## Data: 15,822 corrections on 1,236 piles
Grasps 6,122, places 5,020 (879 of them during the lowering; 45 contradicting ones out), pushes 4,262, views 418. Round one had 5,347. No pile of any test set; samples replay exactly. Combined 09:12 in data/corrections/round-2.

## Recipe
- Start: step 1,000 of round one. Alternative k: finishes more today, but does not pull back at all and would lose the views.
- 32 ordinary + 16 correction examples per step, corrections at half weight, as in round one.
- New: `--lie-input 100`; corrections begin at the decision in 80% (was 50%); close and lift 30% (was 15%).

## Time and memory
- Training about 1 h (2.9 s per step measured, plus scoring); up to 1.5 h with fewer renderers. Attempts afterwards 1.5-2 h.
- 51 GB measured with 3+2 renderers; about 42 GB with 2+1, untested. The Gallery must pause its edits; its own test is planned from 10:00 for 2-3 h, so one of the two goes first.

## Stop rules and what each one tests

| When | Measure | Today | Go on only if | Tests |
|---|---|---|---|---|
| Step 500 | way at 51 near grasps after 0.5 s | 0.07 | at least 0.20, range above today | acts on where the piece is |
| Step 500 | way at 397 close goals after 0.5 s (sideways only) | 0.08 [0.06-0.10] | at least 0.20, range above today | acts on where the goal is |
| Step 500 | ordinary windows, error in degrees | round one | not clearly worse | nothing forgotten |
| Step 500 | turn of the plan when the outline is turned 90 degrees | 0.1 degrees (middle) | reported; under 2 degrees = input not picked up, tell Matt before going on | the new input is used at all |
| Step 1,000 | long pieces within 100 mm: hand fits after 1.7 s (114 states) | 0.17-0.28 | clearly above; the box alone allows 0.82 | the turn is right |
| Step 1,000 | old test | 24 of 106 | at least 45 | as good as k again |
| Step 1,000 | wide grasps, places, pushes | 4 of 256 | clearly more | real progress |
| Step 1,000 | views | 47 of 79 | not clearly below | nothing lost |

If step 1,000 misses the old test or the wide starts: a rethink, not a similar third round. The success checks stay as they are.
Comparisons use the same noise draws, four per state; one draw alone moves the plan's end by 8-29 mm.
Afterwards the same weights run once with the new input switched off, which shows what it is worth.

## What not to expect
- The input helps long pieces. Near-square ones (jaws across the long side fit only 17%) must be seen in the picture, which hardly steers the plan today.
- 500 steps move a new layer only a little; its effect may show fully only at step 1,000.

## Questions for Matt
1. Train like this: yes or no?
2. Start from round one's step 1,000 (recommended) or from k?
3. Who goes first, this training or the Gallery's test at 10:00?
