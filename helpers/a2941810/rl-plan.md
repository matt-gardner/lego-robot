# Plan: RL again, as a test of 3 hours

Draft of 30 December, 02:20Z. Background: `rl-page.md`. Starts from the night run's result, after its 106. Nothing here is built yet.

**Question:** does RL raise success on tasks it has not learned from, within 3 hours? Earlier runs could not answer that: the steps were tiny, lessons ran in between, and the tasks changed every cycle.

## Set-up

| | So far | In this test |
|---|---|---|
| RL steps a cycle | 1 | up to 12: 3 passes over the same tries in 4 parts |
| Stop within a cycle | over 20% outside the clip: step taken back | checked after each pass; end at 15%, take back the last pass above 20%; if that was the first pass, repeat it at half the rate |
| Rate | 5e-7 to 1e-6 | 1e-6; doubled for the next cycle if a cycle ends under 8% outside |
| Lessons between cycles | 20 | 5 steps at 5e-6, after the RL steps and before the next play; the lesson loss is also inside every RL step, with corrections of the run's own failures |
| Weight of a try | grows with its length | the same for every try |
| Tasks | new ones each cycle | grasps only, 20 a cycle, 8 tries each |
| Starts | many distances | half 1.5-2.5 s before the closing, half from rest |
| Efficiency reward | in mixed groups and where all succeed | where all 8 succeed: kept. In mixed groups success decides; efficiency only as a small tie-break among successes (at most .1) |
| Groups in which all fail | to the planner for corrections | the same |

The lessons and the efficiency loss are Matt's orders (29 December, 15:15Z), confirmed by the coordinator.

**Several steps** need the probabilities stored at play as the reference. The code can do that (`use_stored`), but it now refuses tries that are more than 5% outside at the beginning. That check must apply to the first pass only.

**Same weight for every try:** divide a try's value by its number of decisions, then multiply by the average number. Up to 6 decisions of each try are drawn, as now.

## RL and lessons side by side

The lessons after the RL steps do not disturb the clip, because the next tries are drawn from the new weights. But they also change the model, so the movement of both is logged in every cycle, on the same tries and the same scale: mean change of the log-probabilities and share outside the clip, once after the RL steps and once after the lessons.

RL should be the larger part. That is not certain: 20 lessons at 1e-5 moved the tries by 2.5 on average. Scaled down, 5 lessons at 5e-6 would still move them by about 0.3, while RL is likely to end near 0.15 at 15% outside. If the first two cycles confirm that, I propose fewer lessons or a lower lesson rate for the rest. Lessons at 20 a cycle and 1e-5 would drown RL.

**What a gain would then prove:** that RL and lessons together help. It would not separate the two.

## The measure

- **40 fixed tasks**, grasps on training piles: 28 from rest, nearly all in piles of 40 and more, and 12 late. RL never plays them for learning. Their failures go to the planner for corrections only after the test is over.
- 4 tries each with fixed seeds, 160 in all, without exploration noise: before the start, after cycle 3, after cycle 5.
- Chosen from tasks the night model solves sometimes, not always or never. For that choice the practice play is used, not the first measurement.
- **What it can show:** if about a quarter of the tries flip by chance, as on the 106, the spread is about 6 of 160. A gain counts from **13 more successes** (8 points). Fixed now, before any result.

## Time

| Part | Minutes |
|---|---|
| 3 measurements of 160 tries, about 13 each | 40 |
| 5 cycles: play about 13, learning about 11, lessons and saving 2 | 130 |
| Starting, changing servers | 15 |
| **Total** | **185** |

Play took 11-17 minutes for 160 tries in the last run, and one gradient over some 800 decisions about 110 s. The 11 minutes of learning are worked out from that, not measured.

## Afterwards

- **13 or more gained:** go on with RL, then the 106 as a check that nothing else has suffered.
- **Between -12 and +12:** no effect shown. Next I would try more exploration noise, or more tries for each task, not simply more hours.
- **13 or more lost:** stop, back to the night weights.
- Guards during the run: closing and turning of the panel, as at night; memory, heat and swap as always.

## Before it can start

1. The several steps: **built** (`Learner.several` in `rl_update.py`), 7 tests on a small stand-in model pass, among them: one pass in one part gives the same result as today's step, and the take-back restores the weights exactly. Not yet built into the run, and not yet tried with the real model.
2. Choose the 40 tasks and take them out of all lists, corrections included.
3. A dry run of one small cycle.

Agreed with the coordinator on 30 December: 4 tries a task with fixed seeds on training piles, the limit of 13, lessons and efficiency as above. Start: after the morning 106.
