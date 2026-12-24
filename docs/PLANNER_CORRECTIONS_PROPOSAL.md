# Planner corrections as SFT examples: proposal

Nothing here has been trained. Matt decides whether and when. The file format and the loader exist (branch
`helper/corrections-loader`, `docs/PLANNER_CORRECTIONS.md`); this is about which moments to use.

## One example

- **Input:** exactly what the policy had at that decision: wrist image, box, four states and the four targets applied
  before them. The loader rebuilds these from the saved poses. For 18 real decisions the numbers came out equal.
- **Answer:** the planner's next 50 requested targets, 30 a second, from the same joints and speed.
- **Proof:** the whole grasp was carried out in the engine from that state and passed the recorder's own check.

## Which moments

1. **Approach, before any contact, first.** This is where whole grasps go wrong: the hand stops short and stays there.
   The planner continues in one smooth move, so the answer differs from the policy's plan only where it should.
2. **"Close and lift" when the piece is already between the jaws.** Close to what the policy does in good attempts. A
   few keep it from unlearning them.
3. **Backing up after a touch or a miss: later, as a separate step.** No recording contains this motion, and it moves
   the hand away from the piece. Mixed in from the start, it could teach backing up where going on would do.
4. **Successful attempts too,** about one in four. Otherwise every example says "you are wrong".
5. **At most about 4 decisions from one attempt,** at least 1 s apart. A hand that stands still for 5 s gives ten nearly
   equal examples.

## Not teaching what the policy cannot know

- **The piece must be in the wrist image at the decision,** or the box must be known. Leave out moments with neither.
- **Leave out decisions where the nearest grasps failed and a clearly different one was used** (more than 10 mm or 20
  degrees from the nearest). Why the near ones slip is decided by contact details no image shows.
- **Prefer the grasp nearest to where the policy is heading.** This is built in. It keeps the answer a small change
  and makes neighbouring decisions agree.
- **Compare neighbours.** Where two decisions half a second apart lead to clearly different grasps, use neither.

## Weight and test

- A tenth to a fifth of the loss, beside the usual examples, not instead of them.
- Judge by success on the validation piles, whole and late starts apart, and by one number that is cheap to follow: how
  far short the hand stops, by reach of the piece. Not by the error against the planner.
- The strongest objection to test first: ordinary recordings shifted off their path already teach coming back from 1 to
  4 cm. If the policy ignores the box while hovering, more examples of the same kind may not help. A cheap check needs no
  training: move the box by 30 mm at a hovering decision and see whether the plan follows.
