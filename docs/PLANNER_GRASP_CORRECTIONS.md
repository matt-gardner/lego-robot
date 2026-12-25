# Grasp corrections by the planner

At a decision of the policy's own attempt the scripted planner starts from exactly that state and finishes the grasp. What it
does becomes a training example (DAgger). File format and loader rules: `PLANNER_CORRECTIONS.md`, where the branch has it.
This page: which sets to use, how to make more, how to check new weights. State of 25 December 2026, engine 0.6.23.

Sets are data, not code: `corrections/` below the shared results folder (`/mnt/data/lego-planner-takeover` in the sessions).

## Sets to train on

6,580 recordings, all on training piles, each carried out in the engine and passed by the recorder's own check:

| set (each name ends in `-20261225`) | recordings | states |
|---|---|---|
| `grasp-same-state-remade-quick2` | 1,996 | several pieces grasped from one state, so only the command differs |
| `grasp-same-state-new-piles-quick` | 1,158 | the same, on further piles |
| `grasp-near-quick` | 1,288 | hand made to stand or arrive near the piece |
| `grasp-attempts-remade-quick2` | 951 | decisions of the policy's own attempts |
| `grasp-attempts-4-quick`, `grasp-attempts-5` | 214, 278 | the same, attempts of weights 012363 |
| `grasp-attempts-4-same-state-quick`, `grasp-attempts-5-same-state` | 189, 214 | several pieces, from those attempts |
| `grasp-close-now-final2` | 280 | hand in place, jaws open: close at once |
| `grasp-attempts-4-close-now`, `grasp-attempts-5-close-now` | 7, 5 | the same, from attempts |

- 424 copies of motions that are in two sets must be left out: `results/round-two/twice-quick2.json`.
- Sets with the same names and other endings are earlier versions. They stay unchanged as a record; do not add them.
- For evaluation only, on validation piles: `EVALUATION-ONLY-grasp-near-20261225`,
  `EVALUATION-ONLY-grasp-same-state-remade-final-20261225`, `EVALUATION-ONLY-grasp-close-now-20261225`. The loader refuses them.

## Rules the examples follow

- `src/so101/correction_selection.py` chooses. Left out are states where the first grasp tried failed and a clearly different
  one was used, states where nearly the same picture mostly gets a clearly different answer, and hands that rise over 20 mm
  to get away without need. From one attempt it takes a few of each kind of moment, with the hand clearly elsewhere.
- The policy carries out 15 of 50 targets, then plans again. So the first 0.5 s of an answer matters most: a hand standing
  within 80 mm of the grasp starts quickly, one already in place closes at once.
- An answer must hold when the planner is asked anew every 0.5 s. `scripts/planner_in_steps.py` tests that.
- States of one group (`correction.same_state`) are used together or not at all.

## Making more

All scripts explain themselves with `--help`; run with `PYTHONPATH=src:scripts`. Finished work is not repeated after a stop.

1. `correct_attempts.py DATA ATTEMPTS OUT`: corrections of a folder of attempts, stored with motion and plans.
   With `--per-attempt 4`, 83 attempts took 6.5 minutes on 17 processes; without it (every decision) 40 took 19.
2. `other_targets.py DATA ATTEMPTS OUT`: further pieces from the same states.
3. `close_now.py DATA OUT --attempts ATTEMPTS`: states where only closing is missing.
4. `remake_corrections.py DATA OLD_SET OUT`: the same states again after the planner changed.

Attempts for training must come from training piles; the scripts refuse others. Publish into a new folder, never over an old one.

## Checking new weights

`check_weights.py DATA OUT ATTEMPTS... --before OUT_OF_OLD_WEIGHTS` compares grasps from rest, places begun while lowering and
pushes, with a probability for chance. Let the new weights play the same starts and seeds: then attempts are compared in pairs.

Test on validation piles only. Attempts on training piles, such as attempts-4 and -5, often begin where the training sets hold
corrections, so success there may be memory. The plan for the next weights, its limits and all starts: `results/weights/README.md`.

Weights 012363 on validation piles (folders `results/weights/012363-validation-*`):

| | 012363 |
|---|---|
| grasps from rest | of 50: within 3 mm 12, turned right 11 (chance 12), closing would have worked 11, succeeded 1 |
| places begun while lowering | 16 of 26 succeeded, 24 ended outward |
| pushes from rest | of 29: ever low, near and behind the piece 6, succeeded 0 |
| pushes, hand placed near | 1 of 58 succeeded |

## Looking

`planner_takeover.py` tries the planner at every decision; `render_takeover.py` draws the policy's plan (orange) and the
planner's (blue) over each other, half transparent. `render_side_by_side.py` shows two weights from the same start.

## Open

- Whether further rounds on these sets make the policy better. One round has been trained and gave 012363; the sets above are
  later than that and have not been trained on as they are listed here.
- The official success check can miss a grasp in which both jaws press on a still piece. `success_check.py` counts such cases.
  The check itself is unchanged; changing it is Matt's decision.
