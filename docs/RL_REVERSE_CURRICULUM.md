# RL by reverse curriculum: design

Status: reviewed, being built; no RL run yet. Matt's direction: start each episode late in one of our recordings, train the
finish, and move the start earlier as success rises. All numbers below are from simple piles (under 40 pieces).

## Where the policy stands (weights i, step 8,363; policy successes)

| Handover | Exactly on the path | 5 mm beside | 10 mm | 20 mm |
|---|---|---|---|---|
| Grasp, at close | 11/12 | | | |
| Grasp, 0.7 s before | 9/12 | 3/5 | 2/5 | 1/5 |
| Grasp, 1.5 s before | 9/12 | 3/5 | 2/5 | 1/5 |
| Grasp, 2.5 s before | 2/5 | 2/5 | 3/5 | 1/5 |
| Grasp, start of approach (4.6 s) | 0/12 | | | |
| View, 2 s before the hold | 9/13 | 5/8 | 6/9 | 3/8 |
| View, start of approach (3 s) | 6/13 | | | |

Cells with 5 to 9 trials are from a batch that is still running. Holding still succeeded in none of these starts so
far; recorded targets succeeded in all that were tried.

## One update

1. **Collect.** Choose 16 starts. Run 8 episodes from each, all from the identical saved state, each with its own
   noise. 7f2e486f's episode server steps the physics (engine 0.6.22), one GPU process renders and decides for all slots.
2. **Reward.** 1 for success by the recorder's own checks, 0 otherwise. No shaping at first. Errors are dropped, never
   counted as failures. Episodes end when success is confirmed, on a clear failure, or at the start's time limit.
3. **Advantage.** Success minus the group's mean, divided by its spread. Groups that all succeed or all fail teach
   nothing and only move the curriculum.
4. **Gradient.** Clipped policy loss over the denoising steps (`flow_rl.py`), plus an ordinary SFT batch from the
   training view in every update, so the policy does not forget. Its weight starts where both gradients have about the
   same size and is then fixed. In a small test, an SFT loss that pulled against the reward at this weight left little
   progress, so the first run compares this weight with a smaller one. One pass over the data, small learning rate,
   FP32 weights, gradient clip.
5. **Undo rule.** If the policy ratio or the SFT validation error leaves its range, the update is undone. The ranges are
   fixed before the run, from the spread measured in the tests and in ordinary SFT training.

## Policy probability

* Actions are sampled with noise in every denoising step, so each step is a Gaussian with a known probability.
* Noise acts on normalized offsets, whose size grows along the chunk (about 0.3-1.7 degrees at the first step, 2-13
  at the fifteenth). The same noise number therefore means small changes now and larger ones later. The scale is
  chosen by measurement: the largest at which late starts lose no more than about 10 points of success.
* About 16 of the 50 planned steps are carried out. The loss credits only those. This is exact, not an approximation:
  an action step attends only to earlier ones, so what comes later cannot change it (checked on the real weights:
  effect 0.0). The 26 unused values of each step do influence the joints, so they count in every denoising step but
  the last.
* Batched and single evaluation differ slightly (up to 0.027 normalized). So the old log-probs are recomputed once with
  the unchanged weights, in the same batches as the update. The ratio is then exactly 1 before the first change; a test
  insists on it.

## Starts

* **Defined by phase and seconds**, never by percent: grasp before close; place before place and before transport;
  push before its last stroke; view before the hold.
* **Pool:** training recordings only, piles under 40 pieces: grasp 739 recordings (436 piles), view 1,475 (455),
  place 277 (275), push 274 (267). A start is used only if the recording's own targets still succeed on 0.6.22 and the
  outcome is not already reached.
* **Position:** each command has its own front, moved in steps of 0.25 s to keep success near 30-70% over the last 64
  episodes. First guess: grasp 2 s before close, view at the start of the approach.
* **Mix:** 75% at the front, 20% later (easier), 5% from the full start. Full starts succeed in 0 of 12 now, so their
  groups all fail and teach nothing; their share grows as the front moves back.
* **Repeats:** enough starts are prepared that none is used more than three times in 100 updates. That needs at least
  534 different starts for 1,600 groups, from several times and offsets per recording.
* **Offsets:** half of the starts at the front stand 5-20 mm beside the path, checked for free space
  (`off_path.beside_path`).
* States are saved once per start and restored in about a millisecond, together with the recorder's counters. They belong
  to one engine build, so starts for training are prepared only once that build is fixed.

## Reuse and leave behind

* **Reuse:** `flow_rl.py`, the group comparison, FP32 master weights, the shared image-and-text pass across denoising steps.
* **Leave:** `train_trajectory_rl.py` (2,927 lines tied to the MuJoCo simulation). Also unfit for us:
  * its log-probs covered all 50 steps in every denoising step but the last, which only adds noise;
  * its objective was reward only, with no SFT loss against forgetting;
  * its starts were a fraction of the recording.
* `rl_calibration` and `rl_difficulty`: the idea of adapting the start stays, the code does not (fixed groups of 4,
  starts as fractions, a 40-60% band).

## Checking that it works

* **Validation piles only, no exploration noise:** fixed late starts (on the path and 10 mm beside it) and full starts,
  for all four commands, at the start and after every 25 updates. Two seeds per start, because the counts are small.
  Reported as counts.
* **Share of mixed groups** (some succeed, some fail) in every update: only these teach.
* **SFT validation error and the 25 mm probe** at the same points.
* **Control:** the same weights continued with SFT alone for the same training time, tested on the same starts.
* Training success says nothing by itself, since the starts move.

## Order

1. Tests: ratio 1 before any change, the known-answer problem, restored start equals full replay.
2. Speed: whole loop, episodes per hour for grasp from 2 s before close, with and without training beside it.
3. Noise scale.
4. First run: **grasp only**, front at 2 s, 100 updates against the control. Success means more grasps from the fixed
   2.5 s start on validation piles, without losing the easier starts or raising the SFT error.
5. Then view, then place and push.

## Cost, to be measured

128 episodes per update. The 16-slot test ran 4,637 grasp episodes an hour without a policy, on a crowded machine and
with half of them holding still. At that rate collecting takes about 100 seconds per update. The gradient step is not
measured. SFT and RL training share one GPU, so RL replaces the SFT run while it is on.

## Measured, and decided by the coordinator (Dec 23)

* Matt allowed RL to start once we judge it ready.
* 32 slots give 2,260 grasp episodes an hour from 2 s before the close, 48 slots 2,193, 16 slots 1,911. The GPU is the
  limit: rendering and the policy share it.
* Noise 0.1 costs little: 96 of 128 successes against 99 without noise, and 13 instead of 8 of 16 groups are mixed.
* The gradient takes most of an update if all decisions are used. `--decisions` takes a random few per episode and
  weighs them so that the gradient is right on average.
* 16 decisions per gradient batch. With 32, the process held 57 GB.
* The first run starts from the best of i2, j and k on the same validation starts, on engine 0.6.23.
* 16 starts with 8 episodes each. SFT training stops while RL runs; recording goes on.
* An SFT-only control with the same learning time follows, from the same weights.

Run it with `scripts/train_rl.py`, started through `scripts/sync_gpu_dashboard.py --local`. Every start of the trainer needs
fresh server folders. Started again with the same output folder, it continues after the last finished update.
