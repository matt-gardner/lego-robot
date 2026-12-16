# lost-brick branch notes (L1 / N1 / L2)

## Root cause (s14_squeeze_launch_t566 under B's UNIFIED_ROW+TANGENT_BIAS; also on 0.6.11 defaults)
State: fasttests/states/s14_lost_brick_t194.json (bodies at about 1e9 mm, 1e8 m/s, 3e9 rad/s), pair 0904/3001p03.
A speculative row with gap 2.9e9 mm (prediction 3.07e9) built BOTH arms from A's witness point, so
B's arm was about 2.4e9 mm. n.K.n with K = 1/m - [r]x I^-1 [r]x cancelled to -3.8 (m = -0.26), PGS
diverged to 1e296, then velocities went NaN and the "lost brick" assert fired. Released af166cc panics
on the first step from this state.

## Fixes on this branch
- L2 (default ON): effective masses (n.K.n, tangent k11/k22) fall back to the cancellation-free
  sum form only when the matrix form is non-positive or non-finite, which a valid row never is.
  Ordinary rows keep their exact arithmetic. t194 steps finitely.
- N1 (default ON): a step that panics or leaves a non-finite pose/velocity poisons the World.
  Later step() calls raise EngineError("world is poisoned ...") until reset()/restore().
- L1 (opt-in, LEGOPHYS_SPEC_ARM_B=1): speculative rows (gap > 5 um) take B's arm from B's own
  witness (poses[b]*subshape_pos2*p2). Also fixes t194, BUT B's gates (conv-l1 wheel) show it is not
  neutral on ordinary scenes: pressfit_pair_on_35deg_incline_SLIDE 0.012 -> 13.7 mm,
  s203_wedge_3005p07 6.9e-12 -> 2.82 mm creep. With A's law it lowers corner-drop excess 1.65 -> 0.55 mm.
  => Ordinary scenes DEPEND on speculative rows using A's point for both arms (single application
  point, zero couple from p2-p1). Note for the impacts helper and B: the "wrong lever arm on speculative
  rows" hypothesis is real for corner impacts, but switching to B's witness alone breaks seated slides;
  a consistent single application point (e.g. the midpoint, applied to both arms) is the untested
  next candidate.

Scene: stress_lost_brick_extreme_speculative (gated: 20 steps, no EngineError, finite poses).
Repro scripts: outputs/physics-stress-robust/lost-brick/ (poison.py, lost*.py).
