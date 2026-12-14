# Original-law merit + nonnegative multiplier trial correction — still RED

Successor to source995e974, whose full failed six-case population remains bundled
under multiplier-chart-001. This correction changes ONLY root-search trial math:
beta/gamma trial coordinates stay in their ORIGINAL nonnegative domain, and
monotone backtracking uses ORIGINAL projection-map/cone defect, not merely chart
equation residual. Native laws, responses, physical coefficients,256total-call
bound, all fixtures, candidate ranking and final1e-6 acceptance remain unchanged.
No iteration/parameter retuning, root seeding, target/tick/outcome selector,
physical damping/compliance or compensation force.

## Unchanged declared six cases

| Case | Charged calls | Correct-chart original-map norm | Outcome |
|---|---:|---:|---|
|Measured06 postlocal|256|.03994638149|RED|
|All-row permutation|256|.03994638149|RED|
|Proper world rotation|256|.03994638149|RED|
|Symmetric original root|1|0 exactly|Exact no-op|
|Original05 prelocal|256|.06155704317|RED|
|06normal-block prelocal|256|15.49834563|RED|

All analytical Jacobian controls remain<=2.4e-11 relative finite-difference error.
Final sign/cone/original-map checks reject EVERY unconverged candidate. Trial
forces are never applied to a World. The correction prevents attractive but
anti-dissipative chart minima from being accepted; it does NOT make the solver
robust within the declared budget. Do not equate smaller residuals with a fix.

Both normalized and multiplier active-chart World cold/same-state experiments
remain NOT RUN because their predeclared prerequisite cohorts remain RED.
The cfg(test) integration scaffolding is disabled by default; no new wheel or
production runtime is proposed. Pinned643b229 wheel/native025ce56 and its
parent-qualified cold PASS / same-state RED / original-law root stay separate.

## Overall result of this bounded implementation phase

A fully generic current-law active chart can reach a native-verified original-law
root rapidly from some starts, rejects the false mode, preserves exact no-op and
row/world symmetries, but lacks global robustness from the earlier prelocal
states. Replacing an unqualified solver based only on the favorable four-control
population would be wrong. Further work needs a defended inequality-constrained
nonlinear globalization or exact original-normal-law preconditioning, with the
SAME complete failure population, original-map/cone/momentum validation and
unchanged native work/quality/task gates—not another arbitrary warm heuristic,
threshold/slop/material change or selected-task success.
