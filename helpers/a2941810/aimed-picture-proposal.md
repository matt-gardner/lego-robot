# Aiming the action part at the told piece (on paper, for Matt; nothing of it has been run)

## Why
The model plans almost without the picture. Turning only the piece changes its plan by 0.4 degrees where the planner's changes by 87; a picture of another pile moves the hand by 1.7 mm.
The picture part does see how the piece lies, but passes on only 8 x 6 coarse tokens for the whole picture. The piece covers 2 to 8 of them, and the action part gives them no more attention than their share of the area.
Before the connector the same picture part has 32 x 24 finer patches. The action part never gets those.

## What would change
**A. Close-up tokens (my recommendation).** Cut the told box, a quarter larger, out of the 32 x 24 patches, bring it to 4 x 4, and give these 16 tokens to the model beside the others.
- New weights: one projection of 768 x 960, about 0.7 million (the action part has 98 million). It starts at zero, so the model begins exactly as it is now.
- Inputs stay as decided: direction, pixel box, picture. Nothing more is told, and the language model stays frozen.
- Without a box (piece out of view) the 16 tokens are switched off.
- Prefix 121 -> 137 tokens, so deciding takes perhaps a tenth longer (estimate).

**B. The same, weighted by the predicted mask.** In heaps this would keep neighbours in the box from being taken for the piece.
- Catch: today's mask is made AFTER the plan, out of the action part's own features. It would have to be asked for by the told box instead, so the mask head has to be trained anew.
- Its overlap with the true mask is 0.61 now. A wrong mask would hide the right piece.
- So only as a second step, if A works on free pieces but not in heaps.

**Not recommended: one average over the mask.** An average keeps what the piece looks like and loses which way it points, and that is just what is missing.

## What must be trained again
Only the new projection and the action part, from today's best model. The picture part and all data stay. Recorded pictures needn't be rendered anew.

## How we'd test it in about 20 minutes
1. Processor, ~5 minutes: the small reader of tonight on the cut-out patches. Tonight, from the coarse tokens, it got 42% of unseen piles within 15 degrees (19% without the picture, 75% if the lie is told). If the cut-out isn't clearly above 42%, stop here.
2. GPU, ~15 minutes: tonight's learning test with A, same 426 scenes, same scoring on 107 unseen scenes and 66 on validation piles. Pass: the plan follows the piece by 0.2 or more on UNSEEN piles and still climbs.
3. Only then a round with the turn mix, judged by the 106 and the 148 as always.

## What it doesn't solve
- The test scenes show pieces lying free. Heaps have to be tested apart.
- If it only learns the taught scenes by heart, more different scenes are needed, not another input.

## The decision
May we give the model close-up tokens of the told piece (A)? It is a change of the model's design, though not of what it is told.
