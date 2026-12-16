# Paired re-judge: engine-vs-trajectory attribution of pile failures

**Why.** Check80 acceptance counts swap about 14 seeds in each direction between builds. That is trajectory chaos,
and it hides fixes worth a few piles. The paired re-judge attributes every failure to engine or trajectory.

**Inputs.** Two or more check80 runs (same seeds, list, and generator), one per build.

**Steps** (tool `fasttests/rejudge.py`; outputs go under `outputs/physics-fasttests-001/rejudge/<release>/`):
1. **Export.** For each run, `python rejudge.py export RUN_DIR TAG OUT` using THAT run's build. The build must match
   pile.json's native sha; mismatches are skipped. This restores every `failed_attempt_*/world.snapshot` and writes a
   portable end state (poses + velocities) per failed pile.
2. **Evaluate.** For each build, `python rejudge.py eval OUT TAG` (resumable). Every exported state from every run is
   rebuilt cold on that build and run for 2 s. Recorded: the worst body's motion in the 2nd second and the deepest
   overlap at the end. A state fails on a build if motion > 0.1 mm or overlap > 1 mm.
3. **Oracle.** `python rejudge.py oracle OUT` runs Lego-scale Rapier with Coulomb friction, once per state, recording
   per-body motion. For states involving tubes or annuli, rerun with `FASTTESTS_GEOM_TOL=7.8e-8` (hi-res faceting) at
   ≤ 2 parallel jobs, because it is memory-heavy.
4. **Report.** `python rejudge.py report OUT` writes `report.jsonl` and prints per-build counts and a cross table.

**Labels** (per failed pile, judged on the origin build's worst mover):
- `PHYSICAL`: Rapier-Coulomb also moves that body (≥ max(0.1, 0.5 × legophys)). Not an engine defect.
- `SHARED_ENGINE`: fails cold on every build and Rapier holds it.
- `ENGINE_DIFF`: fails cold on some builds but not others. The cross table shows which build fixes or regresses it.
- `TRAJECTORY_OR_WARM`: holds cold on every build. Either the generation trajectory was unlucky, or the failure
  needs warm-start state (cf. s259, s505). Confirm by warm-restoring on the origin build.
- **Bimodal flag:** if a state's verdict flips under sub-µm nudges (as in s614), run an n = 10–20 ensemble
  (`s614_ensemble.py` pattern) and judge it by median and fraction.

**Release metric.** For each build, report the engine-attributable failures in its own run (fails cold on own build
and not PHYSICAL), plus the cross table "states from run A that fail on build B". A build that fixes something shows
it as states from older runs passing cold on the new build. That signal doesn't depend on acceptance-count chaos.

**Limitations.**
- Gate-only rejections (ejection, post-accept) on piles that passed the generator are not yet exported. Add their
  `pile_*/world.snapshot` the same way if needed.
- A cold rebuild drops warm-start impulses.
