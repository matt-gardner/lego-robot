# Planner corrections as training examples

Status: loader and trainer options (`--corrections`, `--corrections-batch`, `--corrections-weight`) tested on the CPU with stand-in rendering. No training has used them, and nothing in the live SFT view changed.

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
| `moment` | `hovering`, `late`, `early` or `close and lift`; without it the decision's number tells early from late |
| `source_state` | `recording` if the state comes from a recording and no policy was involved; then `weights` may be null |
| `same_state` | `id` of the state, if several recordings start in it with different targets |
| `use` | `evaluation only` for states on validation piles; no trainer takes these |

Further fields may be there and are ignored. Every correction needs its own `recording_id` and `recording_sha256`.

Place: `data/corrections/<set>/trajectories/pile_NNNN/traj_<id>/`. Pile and robot files are found in `data/`, without copies or links.

## Rules

1. **Targets are the planner's only.** A window starts at the decision frame or later. The three frames before it are history: what the policy did, which is right as input.
2. **Row k is the requested target at frame k after the start**, stored as the change from the target applied just before it, as in all our training.
3. **At least 53 frames from the decision on** (1.8 s), or there is no window. Longer standstills are cut out as in any recording, but a window that begins before the arm comes to rest may run on into the recorded hold: "move a little, then stay" is worth learning.
4. **Never into the main view.** `add_new` refuses anything with a `correction` entry. The set gets its own view beside it.
5. **Only training piles.** Refused: piles of the validation set, reserved ones and those kept for later sets.
6. **Only confirmed successes** by the recorder's own check.
7. **Never shifted off the path.** These states are off it already.

## One state, several targets

Recordings with the same `same_state.id` must agree to the bit up to the decision; one that does not is left out. When a window that starts at the decision is drawn, up to three other targets of its state come into the same batch, with the same noise. So only the target tells their answers apart.

On validation piles the same construction is a test (`so101.same_state`, `--same-state`): the error of each plan, and `separation`, how far the policy's plans for two targets part along the way the planner's do. 1 is as far as the planner's, 0 means that the target makes no difference.

## Into a batch

`publish_corrections(root, main_view)` builds the view and returns a reason for each recording left out. `CorrectionBatches` renders and assembles windows with the same code as every other example, scaled with the model's own numbers.

First the moment is drawn (`MOMENTS`: hovering 40%, late 30%, early 15%, close and lift 15%). `--corrections-closing 0.3` draws close and lift more often among the windows drawn singly and leaves the others in proportion; it is off by default. States with several targets hardly ever have that moment, so its share of all windows is lower: 9% of the grasps in the first run with 15%. Within a moment each attempt counts the same, however many corrections it has. Half of the windows start at the decision, the rest later; `--corrections-at-decision 0.8` changes that share for the windows drawn singly (windows of a state with several targets always start there). The choice can be saved and continued.

A separate loader, because the main one makes passes without overlapping windows and wants 32 at a time in four commands. A small set of grasps would leave it waiting.

## How the piece lies: `--lie-input`

`stage_rolling_continuation.py --lie-input SCALE` gives a saved state one more input layer, `entity_lie`, from two numbers per piece: elongation times cosine and sine of twice the angle between the long side and the way the jaws close (`lie_between_jaws`).

- **Nothing new is told.** Both numbers are computed from the nine numbers of `entity_box`, inside the model. Training, evaluation and the live server therefore need no other input, and live and recorded poses agree to 0.001.
- **Why then.** In the nine numbers the outline is 20 to 40 times smaller than the position, and round one's weights do not use it: turning the outline by 90 degrees changed no plan.
- **What to expect.** Jaws across the long side they show fit 82% of the long pieces (over 2:1) within 100 mm, but only 17% of the near-square ones. Those have to be seen in the picture.
- **Start.** The layer starts at zero, so the first plans are exactly those of the parent. `--lie-input 100` multiplies its input by 100, as if this layer alone learned a hundred times as fast; the number is kept in the checkpoint as `lie_scale`. Its gradient is divided by the same number: AdamW does not care, but otherwise it alone would fill the clipping and slow everything else (seen at 300: gradient length 5 became 29). In 20 trial steps on grasps it reached a tenth of the position's part in the piece token.
- **What it is worth.** `policy.model.use_lie = False` runs the same weights without it.

A checkpoint with this layer needs this code; older checkpoints load as before.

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
