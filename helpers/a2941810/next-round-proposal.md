# Next round: proposal (Dec 26, morning)

**In one sentence:** more training on the same examples no longer helps; the next step should change which examples are drawn, so that the hand learns the last few millimetres and closes only when it is in the right place.

## What the night showed
- Step 670 stays the best model: 45 of 106 grasps. The continued model (weaker pull, 450 steps) got 46: 14 gained, 13 lost, 95% range -7 to +9 points.
- Its plans are better on paper (grasps -0.25 degrees, pushes -0.17, views -0.16), but not in the next half second beside the piece, where a grasp is decided (1.4 mm worse there).
- With 670's failures repeated and the hand put exactly in the right place, 89% of the late ones and 57% of those from rest would have succeeded; with only the turn corrected 42% and 20% (control without any correction 38% and 11%). Upper limits: no model corrects exactly.
- The hand closes about 1.7 s after it arrives, in the right place or not, and hardly ever tries again. My drawing probably contributes: 32% of the drawn grasp corrections said "close now", 11% "you are close, but move first". Not proven.
- No model reads from the picture how the piece lies (0.000 to 0.002, where 1 would be perfect).

## Proposed steps, one change at a time
1. **Test D and test C** (about 09:00-09:30, approved by the coordinator): 150 steps each from 670. D draws less "close now" (closing share 0.15 instead of 0.5). C leaves out the near turns. Then the 106 with each.
2. **Pairs for closing** (data from about noon): the same moment twice, once in the right place (close), once beside it (move first); also jaws shut on nothing (open, grasp again). 150 steps from 670 with whichever of B, C, D was best; stop lines as before.
3. **Pairs for placing**, the same idea: piece lost (grasp again) or held (go on). In recent attempts 670 missed the piece in 46 of 78 place closings; 1 of those 46 still succeeded. Its own step, after 2.
4. **Longer round (about 450 steps)** only with the step that has shown a gain in play, not only in scores.

## How we decide
- A step counts as a gain only if the paired difference on the 106 has a 95% range above 0, or, for closing, if "in a good place at the first closing" rises by that rule (670: 37 of 84) without more attempts that never close.
- The 106 can only show large effects: the range is about 8 to 10 points to each side. For smaller ones we need more starts; 529 new ones on training piles are ready, and fresh recordings on piles never trained on would be the best help.
- 670 is replaced only if the 106, the control on the 90, the unused starts and the mirror set all hold.

## Decisions for Matt
1. May steps 2 and 3 train on the new pairs, one after the other? (No new inputs, language model frozen, as before.)
2. A retry by rule while playing (jaws shut, piece not lifted after about 1 s: open, up, let the model go on)? It needs no training, but it is a rule outside the model. I would measure it, not use it silently.
3. New recordings on piles that no training has seen?
4. Reading how the piece lies: leave it until closing and place are better? I would, because the turn is the smaller lever late in the grasp.

## Averaging several plans near the piece
670 on the 106 with the mean of 8 plans whenever the hand is within 40 mm of the piece: 41 grasps against 45 with one plan (9 gained, 13 lost, -4 points, 95% range -13 to +4). It does what it should: at the first closing the hand's level spread between two tries of one start is about half, and fewer hands are turned wrong (4 of 90 against 10). In a good place at the first closing 42 of 84 against 37 (+6 points, -2 to +15: undecided). But it doesn't grasp more. So chance is probably not the main cost; the error that all plans share is. Not to be followed now; perhaps again on top of a model that has learned to close in the right place.
