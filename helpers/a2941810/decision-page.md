# Is the reinforcement learning learning, and what should change?

Decision page, Jan 2 2027, 06:00Z. **Decided 06:41Z: option B, in the run since update 42.**

**Check of B, 08:16Z: passed.** With a known cause spread over the whole try, learning from all decisions points the right way at 0.124 (0.127 in the exact form the trainer uses), from 8 decisions at 0.055; chance about -0.02 to +0.03. That is worth about 5 times as many tries. With the real outcomes of the same update, two halves of the tasks still do not agree measurably (-0.005; chance -0.015 to +0.019). So B removes a known loss; whether real outcomes carry enough signal is still open.

**Short answer.** So far there is no measurable gain, and one likely reason is cheap to fix: each try is judged by its outcome, but we learn from only 10 of its roughly 47 decisions. I recommend learning from all of them. Keep GRPO.

## What we do now

An update plays 20 tasks, 8 times each, with random noise added to the robot's plans. Within a task, whatever the successful tries did is made more likely, and whatever the failed ones did less likely. A "decision" is one plan of the model (about half a second of motion). An update takes about 19.5 minutes: 11.5 playing, 6.5 learning, the rest overhead.

## What we know

| Question | Result (95% range) |
|---|---|
| Better on the fixed test after 25 updates (10 tasks each)? | 109 of 156, against 113 before with the same random seeds: -4 (-14 to +5). From rest 38 of 80, against 42 |
| Is the other method (DiffusionNFT, which credits whole plans) better? | No evidence. On tasks never trained on, neither method clearly favoured what successful tries did |
| Do two halves of one update's tasks teach the same? | Not measurably: -0.002 and +0.002 on a scale where 1 is identical; chance gives about -0.013 to +0.015 |
| Could we see a signal at all? | Partly. When we set the outcome ourselves, so that its cause is known, the update points the right way: 0.13 if the cause lies in the decisions we learn from, but only about 0.055 if it is spread over the whole try, as in reality (chance: up to about 0.07; measured with 8 of 47 decisions) |

The last row is the useful one. Noise in the decisions we skip still changes the outcome, and to the learner that looks like luck. Real outcomes are noisier than this artificial one, so real updates probably do worse than 0.055.

**How long until +10 on the fixed test?** I can't give a number: the best estimate so far is no gain. Even at the top of the range (+5 in 25 updates), it would take 50 updates, about 16 hours.

## Options

"Signal" is how much is gained against chance, counted as if we had played that many times more tries. These factors are calculated, not yet shown on real outcomes.

| Option | Signal | Minutes per update | Comment |
|---|---|---|---|
| A. As now | 1 | 19.5 | |
| **B. Learn from all decisions of a try** | **about 4 to 5** | **about 36** | One setting. Same tasks, same playing, same memory |
| C. Same gain by playing more: about 90 tasks per update | about 4 to 5 | about 90 | Far tasks never played before run out within a day |
| D. Simpler noise: fewer independent random numbers per plan | unknown, could be large | about 19.5 | Needs new code and a trial of a few hours (rough guess) |
| E. Credit only the decisions where successful and failed tries part | unknown | about 19.5 | We would first have to find those moments reliably |
| F. Larger steps | no better direction | 19.5 | Moves faster, also in wrong directions |
| G. Switch to DiffusionNFT | no evidence of a gain | about 19.5 | |

## Recommendation

1. Take **B**. The run continues from where it is.
2. I am checking its main claim right now on saved tries of update 31, beside the run: learning from all decisions should point the right way at about 0.13 instead of 0.055. Result at about 08:45Z (estimate). If you want to be sure first, wait for it; if it fails, I withdraw B.
3. Prepare **D** as the next step, without touching the run.
4. Judge by the fixed test after update 50, played twice. It can show changes of roughly 7 or more of 156. With B from update 41 on, that test comes in about 6 hours; without B in about 3.5.

**What could be wrong:** B helps most if success depends on many decisions of a try. If one or two moments decide, its gain is less certain. And B makes the direction better, but it cannot create a signal where the noise hardly influences success.

**Your decision:** B, yes or no? And may I prepare D?
