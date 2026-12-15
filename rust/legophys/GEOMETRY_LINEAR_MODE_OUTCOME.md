# Audited geometry-linear original-law modes: 13/13 numeric PASS, not engine qualification

Frozen plan `69bf16f487666a5eb1a28e1c372d9c5cff7a31b4` (plan SHA256
`bbd104105cf81501b3b90e004d6c033217732ccfafb764d8006ac76d894ffc7a`),
identity-only audit `7944910`, solver/qualifier implementation
`a1a07674e4c9d04700708313e33f77fc715d7d84`. Candidate execution occurred ONLY
AFTER source pinning and successful compile-only verification. Sole cohort job
`command-14f973bd-9457-424a-8010-87eadd7e6abd` completed exit0 in2.72s test time;
no retry, prefix scan, reallocation, discarded case or root initializer.
Exact release/python test executable SHA256:
`e8e9221852d135eeb11b1898fe406ac093ba210c7fe7766b2ac6fcd574c9e505`.

Artifacts under `/mnt/dockyard/lego-robot-data/outputs/physics-target52-reliability/geometry-linear-001/`:
`basis-audit.json`, `cohort-001/*-report.json`, lossless `*-report-witness.json`,
and read-only reconciliation `qualification.json`. Numeric row packets are NOT
World snapshots. Every candidate uses original source rows/response and current
state, not a loaded numerical root or analytic expected solution.

## Results

| Source family | Cases | Mode work | Original PGS | Total charged work | ONE original-native update norm |
|---|---:|---:|---:|---:|---:|
| Original postlocal |1|14|0|17|9.2707997503e-12|
| All-row permutation |1|14|0|17|1.3216632825e-11|
| Proper world rotation |1|14|0|17|2.4359844646e-11|
| Baseline prelocal |1|14|0|17|5.9953878213e-12|
| Normal-block prelocal |1|14|0|17|1.9828655608e-12|
| Symmetric original no-op |1|0|0|3|0|
| Seven analytic one-contact controls |7|0|2–30|6–34|0–6.5043663066e-7|

All13 pass original-map/cones, affine momentum and independent ONE original-native
first sweep at the unchanged1e-6 tolerance. Reconciler has zero receipt errors.
Five hard real packets each evaluate BOTH roles and BOTH signs (four6x6 full-pivot
LU solves), accept exactly ONE, reject the other THREE using original maps/cones
and actual solved velocity signs. This includes the baseline-prelocal packet
that defeated the preserved64PGS→chart method. The method is finite algebra,
not a better iterative basin or a longer PGS budget. Extra algebraic work is
explicitly charged; units are NOT equal-flop/equal-time PGS equivalents.

Baseline-prelocal examples: correct mode gives rolling speed8.1071317517rad/s,
weak slip0.0506849074mm/s, map6.3397597941e-12 before state application.
Opposite rolling sign computes NEGATIVE rolling/sliding speed and original map
826.8503, so is rejected despite cone feasibility. Swapped role modes have cone/
map excesses up to27985.4241 and are also rejected. No geometry/cone/sign is
clipped or perturbed to admit them. Nonzero normal offset±0.0062518914mm is kept.

Selected generalized-velocity covariance: permutation error5.6843418861e-14;
proper rotation error5.1727511163e-12 native velocity units. Symmetric no-op does
zero mode/PGS work. Affine free-velocity drift remains within the original
operation-scale bound; independent native reconstruction error≤1.8189894036e-12.
The angular-sticking analytic control stops under the UNCHANGED native tolerance,
not exact zero: first independent native norm6.5043663066e-7<1e-6.

## Scope and next gate

**PASS_NUMERIC_ONLY, no World integration authorized by this experiment.**
All new solver code is cfg(test). No production law, runtime wheel, snapshot
format, teacher, dataset, renderer, physical force limit or task gate changed.
Active collection remains unchanged04. Prior failures remain RED, including the
reached-state target52 slip failure; none has been rerun with this method.

The found original-law root still has body spin about
[-3.08625248,7.60604078,0.000155697]rad/s. There is no uniqueness/inevitability/
required-spin assertion, and no claim that solving the original law removes task
slip or certifies forces. This narrow finite branch is NOT a general contact
solver; inapplicable analytic controls use only remaining-budget original PGS.

Ordinary suites after the sole run: default49PASS0ignored;
python49PASS16ignored. No nonignored regression failed. Next work must freeze
additional eligibility/degeneracy and law-mode falsifiers before execution;
any later integration needs a separate explicit plan and qualification gates.
