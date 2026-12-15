# Fast suite vs 80-pile: prediction study (helper/physics-fasttests/suite @ adde899)

Suite: 40 scenes, about 30 s per wheel on 8 cores. Pile numbers come from existing live runs (list-v12, settle 20).

| build (native) | suite pass | pile pass | hard-failure scenes failing |
|---|---|---|---|
| 0.6.5 release (fb975703) | 32/40 | 46/80 | stack_10, s203 partner, 4 harvested (s25 1.7 mm, s49/s65 explode, s52, s54), s123 rocking |
| 0.6.6-pre 4afae4c (989f02bc) | 31/40 | 54/80 | s203, warm squeeze, 6 harvested (3 explode), s123 |
| 0.6.6 release (524768ea) | 31/40 | (bit-identical to 4afae4c on seed 5) | same as 4afae4c |
| f4e+patch-friction (445277ed) | 32/39 (+1 SKIP) | 28/40 (seeds 1–40) | harvested: s25 explodes 9e7 mm; s203 FIXED (0.003 mm); 30° slide accel 100% off |
| F4e alone (fecdd1c7) | 31/40 | n/a here | as 0.6.6 |
| 0.6.7 (3f3901f3) | 34/40 | not yet run | warm squeeze fixed, s25 fixed; s65 PANIC "lost brick 1" |
| blockf 7f26e62 (c148544f) | 31/40 | v22 subset only | — |
| soft-step 76aa6b3 (4a78e731) | 22/37 | not run | 11 regressions (friction accel, impact overlap, stack, rocking/creep) |

## Findings
- **The aggregate suite count does NOT yet predict the aggregate pile count.**
  - 0.6.5 scores 32/40 and gets 46/80 piles; 0.6.6 scores 31/40 and gets 54/80.
  - Reason 1: the harvested scenes were mined from 0.6.6 failures. They are biased against 0.6.6 and cover failure modes 0.6.5 also has.
  - Reason 2: the pile gain from 0.6.5 to 0.6.6 came from F4e support witnesses. The suite registers it as stack_10 FIXED, but that is one scene out of 40.
- **Per-seed prediction is weak, as expected for chaotic piles.**
  - On 0.6.5, scenes from seeds 49 and 65 fail while those 0.6.5 piles passed.
  - The s14 scene passes on 0.6.5 while that pile failed.
  - The 0.6.5 piles for s52 and s54 failed and their scenes fail too.
- **The suite is good at classifying a build's failure modes.** For each build it shows which known failures the build has:
  - explosions from sub-mm overlaps (s25, s49, s65);
  - the partner-tipping wedge release (s203, which patch friction fixes);
  - warm-start squeeze (0.6.7 fixes it);
  - rocking on an edge (s123);
  - regressions in analytic friction and impact overlap (patch friction's 30° slide, soft-step).
  - It also catches crashes: the 0.6.7 panic.
  All of this takes 30 s, against hours for the 80-pile.
- **Recommended use:**
  - Treat a REGRESSED analytic or rest scene as a hard block.
  - Treat a FIXED harvested scene as evidence that a failure mode was addressed.
  - Keep the 80-pile run for release counts. To make the suite predict counts, harvest scenes from EVERY build's pile runs (`harvest.py`), not only 0.6.6's, so the scene set is not biased toward one build.

## Update: de-biased harvest (scene set at 42; harvested from 0.6.5, patch-friction, 0.6.7 and simpf piles)
- New harvest rows: 0.6.5 68, f4e-patchf 24, 0.6.7 16, simpf 12.
- They added only 2 scenes, both from 0.6.7 piles: s210 b58 and s214 b60.
- No body from the 0.6.5, patch-friction or simpf piles met the bar "legophys moves and Rapier holds". Most of their creeping bodies were rapier_only or both_move. That points at a limit of cold extraction, not at clean piles.

Suite pass count vs v22 pile pass rate (seeds 200–279; runs still in progress, so partial):

| build | suite (42) | v22 piles |
|---|---|---|
| simpf 3fa9166 | 35/41 (+1 SKIP) | 10/18 = 56% |
| 0.6.7 | 34/42 | 8/22 = 36% |
| 0.6.5 | 32/42 | 8/20 = 40% |
| 0.6.6 | 31/42 | 7/20 = 35% |
| sq3 26be7b0 | 34/42 | n/a |

- simpf ranks first on both measures, and 0.6.6 ranks last on both.
- 0.6.5 and 0.6.7 are within noise of each other on piles (±11% at n≈20).
- On the list-v12 80-seed runs, 0.6.5 and 0.6.6 swap order (46 vs 54).
- Conclusion: the suite separates large differences (simpf vs the rest) but not differences of a few percent. Severity carries information that the pass count discards: simpf turns the explosions to tens of mm, where other builds reach 1e4–1e13 mm.
- `--quick` is a 19-scene subset (about 20 s) for iteration. Run the full set (about 30 s) before release.

## Reference caveats
- Rapier often moves cold-rebuilt pile bodies more than legophys does: 37/78 harvested bodies move in Rapier only. A cold rebuild of a pile state is not exactly at rest for either engine.
- A scene counts as a defect only where Rapier holds within the limit.
- s123 rocking: Rapier also keeps oscillating (it rotates 14° and then jitters), so it is not reference-confirmed.
