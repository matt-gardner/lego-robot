# rim-normal (EXPERIMENT, not adopted)

Approach-aware cylinder-rim normal: for a vertex or edge contact strictly inside the cone between a cylinder's cap and wall normals, the witness is traced back along the relative velocity over one step, and the contact takes the normal of the feature it crossed last.

## Result on 58f9539, vs the hi-res Rapier-Coulomb oracle

9 perturbed drops per case (drop_sweep.py). Values are legophys median → this branch, with the oracle in brackets.

| Case | Release speed (m/s) | Energy ratio |
|---|---|---|
| 3245a, 0.45 m | 0.62 → 0.43 (0.185) | 0.053 → 0.037 (0.006) |
| 3245a, 0.20 m | 0.36 → 0.17 (0.30), overshoots | 0.077 → 0.021 (0.042) |
| 79306-f1, 0.20 m | unchanged (annular path) | unchanged |

- **Full --slow suite:** 86/106 vs 100/106; 16 scenes regressed. In resting piles, box edges and corners sit on stud rims everywhere. There the one-step back-trace picks cap or wall arbitrarily, and the normal flips from tick to tick.
- **Generation sweep, seeds 1005–1024:** 18/20 vs 20/20.
- **Verdict:** fails the pass bar, so fall back to (c), report-only. A narrower trigger (for example an impact-speed threshold) would be a tuned gate, so it was not pursued.

## Open notes

- **Corner-onto-stud release excess:** 1.2–3.4× the hi-res Rapier speed. It is a sharp-vertex-on-sharp-rim ambiguity with no unique rigid-body normal; parry's EPA interpolates (37° in the 3245a case).
- **Speculative-row lateral kick:** speculative rows at multi-mm gaps apply impulse along the tilted GJK closest-point direction (3245a, tick 147, gap 4.4 mm). B's domain; left alone.
