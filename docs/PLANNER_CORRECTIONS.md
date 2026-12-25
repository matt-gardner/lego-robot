# Planner corrections as training examples

Status: loader written and tested on the CPU with stand-in rendering. No training has used it, and nothing in the live SFT view changed.

## What a correction is

The policy plays an episode. At one of its decisions, usually shortly before it misses, our planner starts from exactly that state and finishes the grasp. The example: the policy's inputs at that moment, with the planner's next 50 targets as the answer. This is the DAgger idea. Ordinary recordings only show states our planner itself reaches, so the policy never learns what to do after its own mistakes.

## Format

An ordinary recording (`trajectory.json` + `motion.npz`) of one uninterrupted episode: the recording's start, the policy's motion, then the planner's. One extra entry in `trajectory.json`:

| Field of `correction` | Meaning |
| --- | --- |
| `attempt`, `decision` | the policy's attempt and its decision, counted from 0 |
| `decision_tick` | control tick at which the planner takes over; must be a camera frame |
| `kind`, `weights` | how the planner went on; which weights played |
| `state_repeats` | true: joints at the decision equal those of the attempt to the bit |

Further fields may be there and are ignored. Every correction needs its own `recording_id` and `recording_sha256`.

Place: `data/corrections/<set>/trajectories/pile_NNNN/traj_<id>/`. Pile and robot files are found in `data/`, without copies or links.

## Making them

- Grasps: `scripts/planner_takeover.py`, `other_targets.py`, `correct_attempts.py`, `remake_corrections.py`, `close_now.py`; publish with `publish_new_set.py`.
- View, place and push: `scripts/continue_commands.py`; count with `report_continuations.py`, publish with `publish_continuations.py`.
- Checks: `check_set_piles.py`, `list_copies.py`, `check_continuations.py` (replay), `replan_in_steps.py` and `planner_in_steps.py` (only half a second of each plan is carried out), `check_weights.py` (a policy's weights).

They need the pinned engine wheel in `DATA/engine` and three settings, as recorded robot files name folders that no longer exist: `SO101_DATA` (the data tree, for the tests), `SO101_ROBOT_ASSETS` (the folder with the robot's meshes, `DATA/robot/assets`) and `SO101_LDRAW_SOURCE` (`DATA/catalog/source`).

## Rules

1. **Targets are the planner's only.** A window starts at the decision frame or later. The three frames before it are history: what the policy did, which is right as input.
2. **Row k is the requested target at frame k after the start**, stored as the change from the target applied just before it, as in all our training.
3. **At least 53 frames from the decision on** (1.8 s), or there is no window. This is the existing rule for recordings.
4. **Never into the main view.** `add_new` refuses anything with a `correction` entry. The set gets its own view beside it.
5. **Only training piles.** Refused: piles of the validation set, reserved ones and those kept for later sets.
6. **Only confirmed successes** by the recorder's own check.
7. **Never shifted off the path.** These states are off it already.

## Into a batch

`publish_corrections(root, main_view)` builds the view and returns a reason for each recording left out. `CorrectionBatches` renders and assembles windows with the same code as every other example, scaled with the model's own numbers.

Each attempt counts the same, however many corrections it has. Half of the windows start at the decision, the rest later (`at_decision`). The choice can be saved and continued.

A separate loader, because the main one makes passes without overlapping windows and wants 32 at a time in four commands. A small set of grasps would leave it waiting.

## To decide before training

- **Weight.** Proposal: a second, smaller batch per step, say 8 beside the usual 32, its loss weighted so that corrections make up about a tenth to a fifth. Too much would teach one kind of grasp at the cost of the rest.
- **Which kinds.** "Carry on" is close to what the policy intended. "Back up" is a motion no recording contains. Learn them together, or the first alone at first?
- **Contradictions.** The policy sees one picture and four frames of history. If two corrections from nearly the same input differ, it learns their average. Prefer one way per state, and check how far kinds differ.
- **Fresh attempts.** Corrections fit the weights that made the mistakes. After training on them the mistakes change, so new attempts are needed, round after round.
- **The measure.** Success on the validation piles, not the error against the planner: many motions succeed, and the error punishes all but one.

## Checked with real attempts

Four successful attempts of grasp-rl-1/weights-25 were saved as if they were corrections from 18 of their decisions, and rendered by the real loader (Dec 24). Against what the policy saw then:

- History, applied targets, boxes, visibility: equal, difference 0.
- Pictures: at most 0.7% of the values differ, by at most 6 of 255 brightness steps. The cause is not established. It is more than between two renders of the same process (1 step, 0.003%).

## Not tested yet

- Corrections made by the planner.
- Any effect on the policy.
