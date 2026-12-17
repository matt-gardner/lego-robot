# Knife-edge audit: LEGOPHYS_SUBSTEP_SWEEPS 120 / 128 / 136 on 0.6.11

`run.py --slow --no-baseline --env LEGOPHYS_SUBSTEP_SWEEPS=<s>` on the 0.6.11 release wheel (159 scenes; reports in
`outputs/physics-fasttests-001/sweeps/s{120,128,136}/`). 128 is the shipped default. A perturbation this small
(+-6% of the sweep cap) must not flip a robust verdict.

| scene | authority | 120 | 128 | 136 | limit | handling |
|---|---|---|---|---|---|---|
| b740_s758_u151_annular_dropout | rapier-held | F 3.4-5.4 (B) | P 0.057 | F | 0.32 | **ensemble gate** (n=20 nudges, release tier); limit from the hi-res Rapier ensemble |
| triage_solver_mid_s419_4162p0a | rapier-held | P 0.162 | P 0.146 | F 0.378 | 0.211 | **ensemble gate** (n=20 nudges, release tier) |
| s203_wedge_3005p07 | analytic (static LP 0.86 of cone) | F 3.74 | P 0.000 | F 3.47 | 0.05 | keep single-run gate. Reason: the analytic static solution holds at ANY solver budget; failing at 120/136 is an unconverged-solver defect, not noise. The 128 pass is the lucky one -> flag to B. Static-env (robustness wheel 9332da9, --slow): dynamic env 6.9e-12 PASS, FASTTESTS_STATIC_ENV=1 **1.747 mm FAIL** — the only gated flip of the static-env diff; same convergence defect, stays gated, with B (friction convergence). |
| rolling_resistance_bar_30374_law | analytic (law) | F 12.2% | P 1.9% | F 6.6% | 5% | keep gate. Reason: the rolling-resistance law must not depend on the sweep cap (single body on the table, no pile); sensitivity is a solver defect -> B/A. **Now a sweep-ensemble gate** (coordinator): median a_fit over sweeps 112/120/128/136/144/256 within +-5% of 40.87; 0.6.12 +7.0%, integ-0613-rc +12.4%, B rolling-live +9.8% -> known FAIL (real high bias), B. Single run kept as REPORT `_single`. |
| pressfit_pair_on_35deg_incline_slide | legophys-only | F 13.59 mm | P 0.012 | P 0.010 | 0.1 | keep gate. Reason: unseating of a seated pair at 120 sweeps is a real failure mode (not near the limit). |
| s110_squeeze_warm_snapshot | legophys-only (warm) | F 0.108 | P 0.095 | P 0.082 | 0.1 | knife-edge on a warm snapshot (cannot be nudged); keep, flagged near-limit; superseded by the 0.6.11 re-record (in progress) |
| generation_sample_v22_s1000 / s1004 | legophys-only SMOKE | P / F | P / P | F / P | 0 failed checks | recorded reason: the generator is chaotic over minutes of simulation; these are smoke samples, not pile-rate predictors. Proposal: REPORT, or gate on the count over the 8-seed sample (<= 2 failures). |
| c80b4_s614_6565_creep_single, stress_mass_ratio_2500 | report-only | | | | | not gated |

All other 148 scenes give the same verdict at 120, 128 and 136.

## Oracle limitation: s614 long window (coordinator, 0.6.13)

The 2000-tick s614 window cannot be judged against Rapier. From the c80b4 s614 end state, Rapier-Coulomb sinks 6565
by 3-5 mm within the first 100-200 ticks: default tolerance in 16/16 runs, hi-res tolerance (FASTTESTS_GEOM_TOL
7.8e-8) in 3/3 completed runs (k=1-3: collapse at ticks 200/150/175, dz@2000 -5.19/-3.35/-3.01 mm). This is an
immediate start-state sink (oracle geometry / initial-contact artefact), not the slow ~tick-1000-1600 collapse seen
on 0.6.12 and integ-0613-sw8 (20/20). The hi-res arm runs one ~3 GB process at a time under the 6 GB container cap,
so it was stopped after 3 runs. Decision: keep the 1000-tick ensemble gate (`c80b4_s614_6565_creep`) and report
the 2000-tick legophys-only no-collapse count as REPORT (`c80b4_s614_6565_long_window`): 0.6.12 20/20 collapse,
rc-d1-curved / rc0613-cap (0.6.13) 0/20.

## Known-open: push_pile_v4_0001_ramp_work_energy (coordinator; B's normal-row convergence item)
Strict gate: tol = n*eps*sum|J_j v_j| (fp summation bound only); no tolerance absorbs these. Expected to pass after B's fix.
- 0.6.13: 3005d0d (body 27) +5.86 uJ static (table) work, ticks 11235-11455.
- gjk-dup-0615: 2362a (body 4) +1.43e-3 uJ static work, ticks 18725-18945. A: touching-band table rows (0 < gap <= 5 um,
  pile.rs ~2545) end the solve with v_n+ ~ +1 um/s under load -> ~6 pW positive work (energy_b4_gjk.json).
- W_proj (projection PE on a part with no moving partner) is checked too; gjk-dup-0615 27205 +3.9e-3 uJ (11895-12115) open.
