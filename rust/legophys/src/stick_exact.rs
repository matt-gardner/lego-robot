//! DIAG (B): exact velocity-form CCP for one island via Clarabel (interior point).
//!
//! min 1/2 (v - v0)' M (v - v0)  s.t.  (J_n v / mu, J_t1 v, J_t2 v) in SOC per touching row,
//! J_n v + bias >= 0 for speculative (bias > 0, frictionless) rows. v0 is the island's velocity
//! with this solve's contact impulses removed (rolling/extra impulses stay in v0). The cone duals
//! z give the impulses lam = (z0 / mu, z1, z2) in the row basis, inside the Coulomb cone by
//! construction. This is Anitescu's relaxation: exact when every loaded row sticks, so the caller
//! accepts it only after the same Coulomb-stick check as the iterative CCP.
use crate::{Body, Contact, M, V};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};

pub(crate) struct ExactStats {
    pub ok: bool,
    pub iterations: u32,
    pub seconds: f64,
}

/// Whether the caller would certainly refuse the solution, because a loaded row slides (stick_filter.rs).
fn filter(b: &[Body], contacts: &[Contact], island: &[usize], col: &[usize], v0: &[(V, V)], rows: &[(usize, [V; 3])], extra_bias: &[f64]) -> bool {
    use crate::stick_filter::{Row, M6, V6};
    let mass: Vec<M6> = island
        .iter()
        .map(|&i| {
            let mut m = M6::zeros();
            m.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(1. / b[i].inverse_mass);
            m.fixed_view_mut::<3, 3>(3, 3).copy_from(&b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros()));
            m
        })
        .collect();
    let start: Vec<V6> = v0.iter().map(|(v, w)| V6::new(v.x, v.y, v.z, w.x, w.y, w.z)).collect();
    let rows: Vec<Row> = rows
        .iter()
        .enumerate()
        .map(|(ri, &(ci, bs))| {
            let c = &contacts[ci];
            let touching = c.bias <= 0.;
            let friction = if touching { c.friction.max(1e-12) } else { 1. };
            let mut row = Row { bodies: [None; 2], of: Default::default(), known: V::zeros(), touching, friction };
            for (k, sign) in [(0, -1.), (1, 1.)] {
                let (i, arm) = (c.pair[k], c.arms[k]);
                let inside = col[i] != usize::MAX;
                row.bodies[k] = inside.then(|| col[i]);
                for (j, dir) in bs.iter().enumerate().take(if touching { 3 } else { 1 }) {
                    let scale = if j == 0 { sign / friction } else { sign };
                    if inside {
                        let turn = arm.cross(dir);
                        for e in 0..3 {
                            row.of[k][(j, e)] = scale * dir[e];
                            row.of[k][(j, 3 + e)] = scale * turn[e];
                        }
                    } else {
                        row.known[j] += scale * dir.dot(&b[i].speed(arm));
                    }
                }
            }
            row.known.x += (c.bias.max(0.) + extra_bias.get(ri).copied().unwrap_or(0.)) / friction;
            row
        })
        .collect();
    crate::stick_filter::slides(&mass, &start, &rows, 1e-3)
}

/// The speeds of `island` without this solve's contact impulses.
fn start(b: &[Body], contacts: &[Contact], island: &[usize], col: &[usize], rows: &[(usize, [V; 3])]) -> Vec<(V, V)> {
    let mut v0: Vec<(V, V)> = island.iter().map(|&i| (b[i].velocity, b[i].spin)).collect();
    for &(ci, _) in rows {
        let c = &contacts[ci];
        for (i, r, imp) in [(c.pair[0], c.arms[0], c.impulse), (c.pair[1], c.arms[1], -c.impulse)] {
            if col[i] != usize::MAX {
                v0[col[i]].0 += imp * b[i].inverse_mass;
                v0[col[i]].1 += b[i].inverse_inertia * r.cross(&imp);
            }
        }
    }
    v0
}

fn columns(b: &[Body], island: &[usize]) -> Vec<usize> {
    let mut col = vec![usize::MAX; b.len()];
    island.iter().enumerate().for_each(|(k, &i)| col[i] = k);
    col
}

/// Whether `solve_island` would certainly give a result with a sliding loaded row.
pub(crate) fn certainly_slides(b: &[Body], contacts: &[Contact], island: &[usize], rows: &[(usize, [V; 3])]) -> bool {
    let col = columns(b, island);
    filter(b, contacts, island, &col, &start(b, contacts, island, &col, rows), rows, &[])
}

/// `island` = dynamic body indices; `rows` = (contact index, basis); bodies not in `island` are
/// treated as prescribed (fixed or kinematic). Writes velocities and impulses on success.
pub(crate) fn solve_island(
    b: &mut [Body],
    contacts: &mut [Contact],
    island: &[usize],
    rows: &[(usize, [V; 3])],
    extra_bias: &[f64],
    ask_filter: bool,
) -> ExactStats {
    let t0 = std::time::Instant::now();
    let mut col = vec![usize::MAX; b.len()];
    for (k, &i) in island.iter().enumerate() {
        col[i] = k;
    }
    let n = 6 * island.len();
    // v0: remove this solve's contact impulses from the island bodies (temporarily applied to a copy).
    let mut v0: Vec<(V, V)> = island.iter().map(|&i| (b[i].velocity, b[i].spin)).collect();
    let undo = |v0: &mut Vec<(V, V)>, i: usize, r: V, imp: V, b: &[Body]| {
        let k = col[i];
        v0[k].0 += imp * b[i].inverse_mass;
        v0[k].1 += b[i].inverse_inertia * r.cross(&imp);
    };
    for &(ci, _) in rows {
        let c = &contacts[ci];
        let [a, d] = c.pair;
        if col[a] != usize::MAX {
            undo(&mut v0, a, c.arms[0], c.impulse, b);
        }
        if col[d] != usize::MAX {
            undo(&mut v0, d, c.arms[1], -c.impulse, b);
        }
    }
    if ask_filter && crate::stick_filter::on() && filter(b, contacts, island, &col, &v0, rows, extra_bias) {
        return ExactStats { ok: false, iterations: 0, seconds: t0.elapsed().as_secs_f64() };
    }
    // P = M (upper triangle), q = -M v0
    let (mut pi, mut pj, mut pv) = (vec![], vec![], vec![]);
    let mut q = vec![0f64; n];
    for (k, &i) in island.iter().enumerate() {
        let m = 1. / b[i].inverse_mass;
        let inertia: M = b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros());
        for r in 0..3 {
            pi.push(6 * k + r);
            pj.push(6 * k + r);
            pv.push(m);
            q[6 * k + r] = -m * v0[k].0[r];
            for s in r..3 {
                pi.push(6 * k + 3 + r);
                pj.push(6 * k + 3 + s);
                pv.push(inertia[(r, s)]);
            }
            q[6 * k + 3 + r] = -(inertia * v0[k].1)[r];
        }
    }
    let p = CscMatrix::new_from_triplets(n, n, pi, pj, pv);
    // A x + s = bvec, s in cones. Row k: s = scale * (J v + known) -> A = -scale*J, bvec = scale*known.
    let (mut ai, mut aj, mut av) = (vec![], vec![], vec![]);
    let mut bvec = vec![];
    let mut cones = vec![];
    let mut layout = vec![]; // (contact, start, speculative)
    let mut r0 = 0usize;
    for (ri, &(ci, bs)) in rows.iter().enumerate() {
        let c = &contacts[ci];
        let [a, d] = c.pair;
        let spec = c.bias > 0.;
        let dirs: &[V] = if spec { &bs[..1] } else { &bs[..] };
        for (j, dir) in dirs.iter().enumerate() {
            let scale = if !spec && j == 0 { 1. / c.friction.max(1e-12) } else { 1. };
            let mut known = 0.;
            for (body, arm, sgn) in [(a, c.arms[0], -1.), (d, c.arms[1], 1.)] {
                if col[body] == usize::MAX {
                    known += sgn * dir.dot(&b[body].speed(arm));
                } else {
                    let k = col[body];
                    let ang = arm.cross(dir);
                    for e in 0..3 {
                        ai.push(r0 + j);
                        aj.push(6 * k + e);
                        av.push(-scale * sgn * dir[e]);
                        ai.push(r0 + j);
                        aj.push(6 * k + 3 + e);
                        av.push(-scale * sgn * ang[e]);
                    }
                }
            }
            bvec.push(scale * (known + if j == 0 { c.bias.max(0.) + extra_bias.get(ri).copied().unwrap_or(0.) } else { 0. }));
        }
        layout.push((ci, r0, spec));
        if spec {
            cones.push(SupportedConeT::NonnegativeConeT(1));
            r0 += 1;
        } else {
            cones.push(SupportedConeT::SecondOrderConeT(3));
            r0 += 3;
        }
    }
    let a = CscMatrix::new_from_triplets(r0, n, ai, aj, av);
    let mut settings = DefaultSettings::<f64>::default();
    settings.verbose = false;
    settings.max_iter = 60;
    settings.tol_gap_abs = 1e-14;
    settings.tol_gap_rel = 1e-10;
    settings.tol_feas = 1e-10;
    // Speed study knobs (perf): defaults reproduce B's settings exactly.
    let envf = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f64>().ok());
    if let Some(x) = envf("LEGOPHYS_STICK_GAPABS") { settings.tol_gap_abs = x; }
    if let Some(x) = envf("LEGOPHYS_STICK_GAPREL") { settings.tol_gap_rel = x; }
    if let Some(x) = envf("LEGOPHYS_STICK_FEAS") { settings.tol_feas = x; }
    if let Ok(s) = std::env::var("LEGOPHYS_STICK_SOLVER") { settings.direct_solve_method = s; }
    if crate::env_on("LEGOPHYS_STICK_NOEQ") { settings.equilibrate_enable = false; }
    if crate::env_on("LEGOPHYS_STICK_NOREFINE") { settings.iterative_refinement_enable = false; }
    let t_build = t0.elapsed().as_secs_f64();
    let mut solver = DefaultSolver::new(&p, &q, &a, &bvec, &cones, settings);
    let t_setup = t0.elapsed().as_secs_f64();
    solver.solve();
    if std::env::var_os("LEGOPHYS_STICK_PROF").is_some() {
        eprintln!("STICKPROF n {} m {} nnzA {} build_ms {:.3} setup_ms {:.3} solve_ms {:.3} it {} status {:?}",
            n, r0, a.nnz(), t_build * 1e3, (t_setup - t_build) * 1e3, (t0.elapsed().as_secs_f64() - t_setup) * 1e3,
            solver.solution.iterations, solver.solution.status);
    }
    let sol = &solver.solution;
    let ok = matches!(sol.status, SolverStatus::Solved | SolverStatus::AlmostSolved);
    if ok {
        let ke = |v: &[(V, V)]| -> f64 {
            island.iter().enumerate().map(|(k, &i)| {
                let inertia: M = b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros());
                0.5 * v[k].0.norm_squared() / b[i].inverse_mass + 0.5 * v[k].1.dot(&(inertia * v[k].1))
            }).sum()
        };
        let v1: Vec<(V, V)> = (0..island.len()).map(|k| (V::new(sol.x[6 * k], sol.x[6 * k + 1], sol.x[6 * k + 2]),
            V::new(sol.x[6 * k + 3], sol.x[6 * k + 4], sol.x[6 * k + 5]))).collect();
        let vpgs: Vec<(V, V)> = island.iter().map(|&i| (b[i].velocity, b[i].spin)).collect();
        if std::env::var_os("LEGOPHYS_DIAG_STICK_FIRST").is_some() {
            eprintln!("STICKEXACT_KE n {} status {:?} it {} KE v0 {:.4e} pgs {:.4e} exact {:.4e}", island.len(), sol.status, sol.iterations, ke(&v0), ke(&vpgs), ke(&v1));
        }
        for (k, &i) in island.iter().enumerate() {
            b[i].velocity = V::new(sol.x[6 * k], sol.x[6 * k + 1], sol.x[6 * k + 2]);
            b[i].spin = V::new(sol.x[6 * k + 3], sol.x[6 * k + 4], sol.x[6 * k + 5]);
        }
        for &(ci, s, spec) in &layout {
            let bs = rows.iter().find(|r| r.0 == ci).unwrap().1;
            let c = &mut contacts[ci];
            c.impulse = if spec {
                bs[0] * sol.z[s]
            } else {
                bs[0] * (sol.z[s] / c.friction.max(1e-12)) + bs[1] * sol.z[s + 1] + bs[2] * sol.z[s + 2]
            };
        }
    }
    ExactStats { ok, iterations: sol.iterations, seconds: t0.elapsed().as_secs_f64() }
}

/// Fast path (perf, opt-in LEGOPHYS_STICK_ACTIVE=1): active-set equality solve of the same CCP.
///
/// If every loaded row sticks, the CCP optimum satisfies J_S v + h_S = 0 on the loaded (active) set S, all
/// three components for touching rows and the normal for speculative rows, and v is the M-projection of v0
/// onto that affine set: unique, the same v the interior point returns. The impulses solve M (v - v0) = J_S' lam;
/// with redundant rows they are not unique, and the eps-regularised quasi-definite KKT
///   [M  J_S'; J_S  -eps I] [v; -lam] = [M v0; -h_S]
/// picks the minimum-norm split. Active set: rows whose current (iterative CCP) normal impulse is loaded; rows
/// with lam_n < 0 are dropped and rows not in S that would penetrate are added (<= 6 rounds). Returns false
/// (nothing written) unless every active touching row is inside its friction cone and every active row has
/// lam_n >= 0; the caller then runs the interior point. B's acceptance check runs unchanged afterwards.
pub(crate) fn solve_island_active(
    b: &mut [Body],
    contacts: &mut [Contact],
    island: &[usize],
    rows: &[(usize, [V; 3])],
    tol: f64,
) -> ExactStats {
    use clarabel::qdldl::{QDLDLFactorisation, QDLDLSettingsBuilder};
    let t0 = std::time::Instant::now();
    let fail = |t0: std::time::Instant| ExactStats { ok: false, iterations: 0, seconds: t0.elapsed().as_secs_f64() };
    let mut col = vec![usize::MAX; b.len()];
    for (k, &i) in island.iter().enumerate() {
        col[i] = k;
    }
    let n = 6 * island.len();
    let eps = std::env::var("LEGOPHYS_STICK_ACTIVE_EPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-9f64);
    // v0 as in solve_island
    let mut v0: Vec<(V, V)> = island.iter().map(|&i| (b[i].velocity, b[i].spin)).collect();
    for &(ci, _) in rows {
        let c = &contacts[ci];
        for (body, arm, imp) in [(c.pair[0], c.arms[0], c.impulse), (c.pair[1], c.arms[1], -c.impulse)] {
            if col[body] != usize::MAX {
                let k = col[body];
                v0[k].0 += imp * b[body].inverse_mass;
                v0[k].1 += b[body].inverse_inertia * arm.cross(&imp);
            }
        }
    }
    let inertia: Vec<M> = island.iter().map(|&i| b[i].inverse_inertia.try_inverse().unwrap_or(M::zeros())).collect();
    let mass: Vec<f64> = island.iter().map(|&i| 1. / b[i].inverse_mass).collect();
    // Row data: for each row and direction, the (column, value) entries of J and the constant h.
    let row_dirs = |ci: usize, bs: &[V; 3]| -> (Vec<(Vec<(usize, f64)>, f64)>, bool) {
        let c = &contacts[ci];
        let spec = c.bias > 0.;
        let dirs: &[V] = if spec { &bs[..1] } else { &bs[..] };
        let mut out = Vec::with_capacity(dirs.len());
        for (j, dir) in dirs.iter().enumerate() {
            let mut known = 0.;
            let mut ent = Vec::with_capacity(12);
            for (body, arm, sgn) in [(c.pair[0], c.arms[0], -1.), (c.pair[1], c.arms[1], 1.)] {
                if col[body] == usize::MAX {
                    known += sgn * dir.dot(&b[body].speed(arm));
                } else {
                    let k = col[body];
                    let ang = arm.cross(dir);
                    for e in 0..3 {
                        ent.push((6 * k + e, sgn * dir[e]));
                        ent.push((6 * k + 3 + e, sgn * ang[e]));
                    }
                }
            }
            out.push((ent, known + if j == 0 { c.bias.max(0.) } else { 0. }));
        }
        (out, spec)
    };
    let data: Vec<(Vec<(Vec<(usize, f64)>, f64)>, bool)> = rows.iter().map(|&(ci, bs)| row_dirs(ci, &bs)).collect();
    let lmax = rows.iter().map(|&(ci, bs)| bs[0].dot(&contacts[ci].impulse)).fold(0f64, f64::max);
    let mut active: Vec<bool> = rows.iter().map(|&(ci, bs)| bs[0].dot(&contacts[ci].impulse) > 1e-9 * lmax).collect();
    let mut rounds = 0u32;
    loop {
        rounds += 1;
        // Assemble the upper triangle of K = [M J'; J -eps I] (columns: v block, then active row directions).
        let mut start = vec![usize::MAX; rows.len()];
        let mut m = 0usize;
        for (ri, (dirs, _)) in data.iter().enumerate() {
            if active[ri] {
                start[ri] = n + m;
                m += dirs.len();
            }
        }
        let dim = n + m;
        let (mut ti, mut tj, mut tv) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..island.len() {
            for r in 0..3 {
                ti.push(6 * k + r);
                tj.push(6 * k + r);
                tv.push(mass[k]);
                for s in r..3 {
                    ti.push(6 * k + 3 + r);
                    tj.push(6 * k + 3 + s);
                    tv.push(inertia[k][(r, s)]);
                }
            }
        }
        let mut rhs = vec![0f64; dim];
        for k in 0..island.len() {
            for r in 0..3 {
                rhs[6 * k + r] = mass[k] * v0[k].0[r];
            }
            let w = inertia[k] * v0[k].1;
            for r in 0..3 {
                rhs[6 * k + 3 + r] = w[r];
            }
        }
        for (ri, (dirs, _)) in data.iter().enumerate() {
            if !active[ri] {
                continue;
            }
            for (j, (ent, h)) in dirs.iter().enumerate() {
                let rr = start[ri] + j;
                for &(cidx, val) in ent {
                    ti.push(cidx);
                    tj.push(rr);
                    tv.push(val);
                }
                ti.push(rr);
                tj.push(rr);
                tv.push(-eps);
                rhs[rr] = -h;
            }
        }
        let kkt = CscMatrix::new_from_triplets(dim, dim, ti, tj, tv);
        let mut signs = vec![1i8; dim];
        for s in signs.iter_mut().skip(n) {
            *s = -1;
        }
        let opts = QDLDLSettingsBuilder::default().Dsigns(signs).build().unwrap();
        let mut f = match QDLDLFactorisation::new(&kkt, Some(opts)) {
            Ok(f) => f,
            Err(_) => return fail(t0),
        };
        f.solve(&mut rhs);
        if rhs.iter().any(|x| !x.is_finite()) {
            return fail(t0);
        }
        // lam = -(multiplier part); velocities = v part.
        let vel = |k: usize| (V::new(rhs[6 * k], rhs[6 * k + 1], rhs[6 * k + 2]), V::new(rhs[6 * k + 3], rhs[6 * k + 4], rhs[6 * k + 5]));
        let speed_at = |body: usize, arm: V| -> V {
            if col[body] == usize::MAX { b[body].speed(arm) } else { let (v, w) = vel(col[body]); v + w.cross(&arm) }
        };
        let mut changed = false;
        let mut cone_bad = false;
        let (mut n_neg, mut n_pen, mut n_cone) = (0usize, 0usize, 0usize);
        for (ri, &(ci, bs)) in rows.iter().enumerate() {
            let c = &contacts[ci];
            if active[ri] {
                let ln = -rhs[start[ri]];
                if ln < 0. {
                    active[ri] = false;
                    changed = true;
                    n_neg += 1;
                    continue;
                }
                if !data[ri].1 {
                    let lt = (rhs[start[ri] + 1].powi(2) + rhs[start[ri] + 2].powi(2)).sqrt();
                    if lt > c.friction * ln {
                        cone_bad = true;
                        n_cone += 1;
                    }
                }
            } else {
                let x = speed_at(c.pair[1], c.arms[1]) - speed_at(c.pair[0], c.arms[0]);
                if bs[0].dot(&x) + c.bias.max(0.) < -tol {
                    active[ri] = true;
                    changed = true;
                    n_pen += 1;
                }
            }
        }
        if std::env::var_os("LEGOPHYS_STICK_ACTIVE_DIAG").is_some() {
            eprintln!("ACTIVECOUNTS {rounds} neg {n_neg} pen {n_pen} cone {n_cone}");
        }
        if std::env::var_os("LEGOPHYS_STICK_ACTIVE_DIAG").is_some() {
            let na = active.iter().filter(|x| **x).count();
            eprintln!("ACTIVEROUND {rounds} rows {} active_after {na} changed {changed} cone_bad {cone_bad} reg {}", rows.len(), f.regularize_count());
        }
        if changed && rounds < 6 {
            continue;
        }
        if changed || cone_bad {
            return ExactStats { ok: false, iterations: rounds, seconds: t0.elapsed().as_secs_f64() };
        }
        // Accept: write velocities and impulses (inactive rows carry none).
        for (k, &i) in island.iter().enumerate() {
            let (v, w) = vel(k);
            b[i].velocity = v;
            b[i].spin = w;
        }
        for (ri, &(ci, bs)) in rows.iter().enumerate() {
            let c = &mut contacts[ci];
            c.impulse = if !active[ri] {
                V::zeros()
            } else if data[ri].1 {
                bs[0] * -rhs[start[ri]]
            } else {
                bs[0] * -rhs[start[ri]] + bs[1] * -rhs[start[ri] + 1] + bs[2] * -rhs[start[ri] + 2]
            };
        }
        return ExactStats { ok: true, iterations: rounds, seconds: t0.elapsed().as_secs_f64() };
    }
}
