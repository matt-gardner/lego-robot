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

/// `island` = dynamic body indices; `rows` = (contact index, basis); bodies not in `island` are
/// treated as prescribed (fixed or kinematic). Writes velocities and impulses on success.
pub(crate) fn solve_island(
    b: &mut [Body],
    contacts: &mut [Contact],
    island: &[usize],
    rows: &[(usize, [V; 3])],
    extra_bias: &[f64],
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
    let mut solver = DefaultSolver::new(&p, &q, &a, &bvec, &cones, settings);
    solver.solve();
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
