# GRPO after the learning fork: one page

Jan 1, for 262ce8a1. Nothing is started. Numbers marked (est.) are worked out, not measured.

**Proposal:** a test of 5 cycles, with the supervised lessons (SFT) paused while it runs. Not beside SFT: see "Beside SFT".

## A cycle

1. 20 starts, 8 tries each, all with the same weights and the exploration noise.
2. Half the starts from rest, half from states kept 1.5-2.5 s before the closing. Training piles only. Starts that the loop's plays solve sometimes come first, so that more groups are mixed.
3. What a group teaches:

| Group | Lesson |
|---|---|
| Mixed | success against the group; among the successes, time and smoothness as a small tie-break |
| All 8 succeed | efficiency only: time .7, smoothness .3 |
| None succeeds | nothing in RL; the start goes to the planner, whose answer becomes a lesson |

4. Up to 3 passes over the tries. Stop at 15% of probabilities outside the clip; take a pass back above 20%.
5. A few lessons at a small rate, including the planner's answers.

Success checks stay exactly as in the plays and the standard test.

## What rl-test-1 showed (Dec 30, grasps only, older engine)

- 100 groups: 66 mixed, 20 all succeeded, 14 none. From rest 29 of 42 mixed, from kept states 37 of 58.
- The 40 fixed tasks with 4 tries each: 62, then 77 after cycle 3, then 71 after cycle 5, of 160. The limit for a gain, fixed beforehand, was +13. So +15 in the middle and +9 at the end: **no effect shown, and no harm**.
- The success during play (90, 75, 100, 88, 89 of ~160) is no trend: other tasks every cycle.
- RL and lessons ran together, so even a gain would not have been RL's alone.
- One cycle moved the log-probabilities by about .09, with 11-15% outside the clip. More movement a cycle would break the clip, so progress comes from **more cycles or more exploration noise**, not from a higher rate.

## Starts an hour

| Way | Plays an hour | Starts of 8 an hour | Mixed ones (two thirds) |
|---|---|---|---|
| Beside SFT, as the loop plays now | ~200 | 25 | ~16 |
| SFT paused, places and grasps | 457 (the standard test on step 390: 236 plays in 31 min) | ~34, with ~11 min of learning a cycle (est.) | ~22 |
| rl-test-1, grasps only | 700-870 | ~47, learning included | ~31 |

Playing alone gives about a third more starts than playing beside SFT. The main reason to pause SFT is a different one, next paragraph.

## Beside SFT

The tries' probabilities are only valid for the weights that played. Measured once: 20 lessons at 1e-5 put 61% outside the clip. 20 starts take 48 minutes at 200 plays an hour, and in that time the loop makes about 80 lessons at four times that rate. So the tries would be useless when they arrive.

A way round it: keep a frozen copy for play and RL, and add its change to the running weights after each cycle. That is not built and not tested. I would build it only if RL alone shows a gain.

## Memory

rl-test-1 peaked at 33-37 GB in the trainer, kept states included (3-11 GB of those). The play server comes on top. SFT paused keeps us under 56 GB (est.); a frozen copy beside SFT would need about 3 GB more (est.).

## How we would know

- New fixed list of 40 starts, 4 tries each, no exploration noise: half grasps, half places, 20 from rest at ordinary distance, 10 far goals, 10 kept states. RL never plays them.
- Measured before, after cycle 3, after cycle 5. **Gain: +13 or more of 160 after cycle 5.** -13 or worse: back to the old weights.
- A control with the same few lessons and no RL step, same length. Without it a gain cannot be given to RL.
- Guards: closes on time .77, turn share .35, on the mean.

Time: 5 cycles of ~35-40 min, three measurements of ~21 min, the control (the same plays are needed for its planner answers, but no RL step) ~2 h: **about 6-6.5 hours (est.)**.

## Before it can start

1. The learning fork. If lessons need far more looks or a higher rate, that comes first: RL moves the model much less than lessons do.
2. Places in RL: rl-test-1 had grasps only. Needs a dry run of one small cycle on the present engine, whose kept states must be made anew.
3. The line from "none succeeds" to the planner: today only a file (`all-failed.jsonl`); it has to feed the loop's own list.

## Decision needed

Whether SFT may pause for 6-6.5 hours for this test, and when.
