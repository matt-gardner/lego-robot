# Why RL has shown nothing so far, and what would change that

Draft of 30 December, 02:15Z, from the saved tries of `rl-sft-2` (1,750 tries, 220 groups, updates 1-10 with the one taken back). No GPU. Script: `rl_look.py`.

## Short answer

1. **The RL steps were too small to matter, for better or worse.** There were 9 that counted, at 5e-7 to 1e-6; the lessons in the same run had 180 steps at 1e-5 to 5e-6. With this optimizer a step moves each weight by about its learning rate at most, so RL can have made up only about 1% of the possible movement. `rl-sft-2` was in effect a second lessons run.
2. **So "RL cost the whole grasps" is not supported.** 82 against 88 on the 106 is within chance (1.1 spreads), and the RL part was too small to be an obvious cause.
3. **What RL rewards is mostly right.** It favours closing earlier and disfavours getting stuck. I found no sign that it teaches waiting.

## The three questions

**Is the gradient dominated by the waiting decisions of failed tries?** Partly. Failed tries have more decisions (35.8 on average, successes 21.1), so 60% of the total weight in mixed groups comes from failures. In failed grasps the hand stands still for 37% of the time before closing, in successes 29%. All of these decisions are made less likely, which is the right direction. But the credit is spread evenly: the one decision that went wrong counts as much as the thirty others.

**How does efficiency weigh a slow success against a failure?** It cannot turn them round. In mixed groups every success has a value above zero (lowest +0.03) and every failure one below (highest -0.38). Only in groups where all tries succeed are slow successes made less likely: 140 of 898 successes, at most -0.40, about 1% of the total weight. (Counted with the time part only; the smoothness part is not stored for each try.)

**Are tries from rest rewarded for late closing?** No. Among pairs of a success and a failure from the same start in which both closed, the success closed earlier in 516 and later in 252.

| Grasps in mixed groups | Success (319) | Failure (337) |
|---|---|---|
| Closes after arriving, median | 3.5 s | 4.4 s |
| Never closes | 1% | 23% |
| Stuck, pressing on something | 9% | 33% |

Stuck tries (198, of which 29 succeeded) have a mean value of -0.43 in mixed groups, so they are discouraged.

## Why we could not have seen an effect anyway

- Models only 0.24-0.44% apart already flip 21-29 of the 106 attempts. One 106 shows differences of about 10 or more.
- Each cycle played other tasks: of 203 tasks only 17 came up twice. So the success during play shows no trend either.
- Only up to 6 decisions of each try are learned from, some 670-880 a cycle, in one step.

## What I would change before RL runs again

1. **Learn more from each cycle:** several steps on the same tries, with ratios against the stored probabilities, until about 15% lie outside the clip. One step reached 2-8%.
2. **Give the credit where it belongs:** starts 1.5-2.5 s before the closing, so that fewer decisions share it, and leave out decisions after a hand has been stuck for 2 s. The second is untested and changes what is learned, so it needs a decision.
3. **Make progress visible:** a fixed set of some 40 practice tasks that comes back every few cycles, so that success on the same tasks can be compared.
4. **Keep the lessons apart:** decide beforehand what counts as a gain, with enough attempts. More seeds on the 106 are ruled out at present; that is Matt's decision.

## Limits of this page

- "At most the learning rate a step" is a property of the optimizer, not a measurement; the weights before and after a single RL step were not kept.
- A small step can still change behaviour: the probabilities of the tries' own decisions moved by 4-8% on average.
- **Lessons move behaviour far more.** Measured once (`rl-sft-1`, update 7): after 20 lessons at 1e-5 the tries' probabilities had moved by 2.5 on average (log scale) and 61% lay outside the clip. One RL step moves them by .05-.08 with 2-8% outside: some 30 to 50 times less.
- "Stuck" means: standing 2 s or more, the order more than 5 mm below the hand, a finger touching more than half of that time. These limits are mine.
