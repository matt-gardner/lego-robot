# legophys fast physics suite

One command validates a legophys wheel in under a minute (8 cores) against analytic,
static-LP and Rapier references on small scenes. Pile runs stay the final check.

    python3 rust/legophys/fasttests/run.py --wheel CAND.whl --baseline BASE.whl -j 8 --out DIR
    #   [--env LEGOPHYS_SOLVER=soft] [--baseline-env K=V] [--only substr,substr]

- Each wheel is installed non-editable (`uv pip install --no-deps`) into `~/.cache/ft/venv-<wheel sha>`.
  Each scene runs in its own subprocess. The subprocess records the loaded `_native` .so path and
  sha256, and refuses to run if that sha differs from the one measured at install.
- The output is a pass/fail table with the baseline diff (FIXED/REGRESSED), plus `report.json` and `report.md`.
- The Rapier reference (`oracle_rapier/`, rapier3d-f64 0.29, test-only, never a dynamics fallback)
  is built once into `~/.cache/ft/oracle-target`.

## References and why
- **Analytic** wherever a closed form exists:
  - Coulomb incline: stick below atan μ; slide at g(sinθ−μcosθ).
  - Rolling: a = ⅔g(sinθ − r_r/R·cosθ).
  - Free-fall contact time √(2h/g).
  - Statics topple (COM over or beyond the support edge).
- **Exact 2D Coulomb LP** (`oracles.wedge_lp_2d`): the minimum cone fraction a wedged body needs.
  Physics A's 3D `static_lp.py` values are quoted for pile extractions.
- **Rapier 0.29 (f64)**: a mature Rust rigid-body engine with exact box/hull contact. It uses a newer
  parry than legophys and a different (TGS-soft) solver, so it is independent of legophys's PGS
  and contact code. Restitution is 0 and friction combine is max, matching legophys.
  Approximations: catalog annular tubes become 24 inscribed convex segments; cylinder end-clip planes are ignored.
- **Why not MuJoCo:** project policy bars MuJoCo from rest, stack and grasp-hold authority, and those
  are exactly the failure modes here. It is not used.
- A scene counts as an engine defect only when its reference says the scene should rest. Harvested
  scenes store the Rapier result in `harvested.json`.

## Frozen-environment extraction (`frozen.py`)
legophys has no static bodies. Partners that must not move are fused into ONE 20 kg compound at
their recorded poses. Its base plate rests on the real table far from the pile (x = y = 0.3 m), so
pile bodies keep their real table contact (μ = 1). Every scene reports the environment's own drift.
`export_state.py` converts a same-build snapshot into portable JSON (poses + manifest paths).
`harvest.py` mines unsettled piles (pile.json final poses) for small scenes where legophys moves
and Rapier holds.

## Failure-mode coverage and which builds fail
See `../../../outputs/physics-fasttests-001/reports/` for tables. A failure-mode scene only counts
once some build fails it:

| scene | fails on |
|---|---|
| stack_10 | 0.6.5 and soft-step |
| s110_squeeze_warm_snapshot | 0.6.6 (fixed in 0.6.7) |
| s203_wedge_partner_dynamic | 0.6.5, 0.6.6 (Rapier holds) |
| pile_* (harvested) | 0.6.6 (Rapier holds) |
| arm identity | any change vs the 0.6.6 golden |

## Tolerances
- **Rest drift 0.05 mm:** 1% of a stud pitch. That is 10× the 5 µm contact slop, and far below the
  pile settle gate of 0.1 mm path per second.
- **Overlap:** 0.1 mm at rest; 0.3 mm during impact, against a 1 mm gate.
- **Accelerations:** 3–5% of analytic, which covers discretisation (legophys hits 0.002%).
- **Extracted scenes:** 1 mm in 2 s. The real creep is 0.2–0.6 mm/s, Rapier references move
  ≤ 0.45 mm, and failures are bimodal (10 mm to km).
