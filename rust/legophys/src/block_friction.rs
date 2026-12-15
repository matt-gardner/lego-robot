//! Block friction solve (M1). After the global PGS exits *unconverged* in a
//! catalog pile, a body can be left creeping with its touching rows pinned at
//! the Coulomb cone although a static force distribution exists (s203 #21:
//! wedge 48°/76°, μ=0.5, static at 0.88 of the cone; PGS saturates 8–12 of 12
//! rows on one face and loads the other face with nothing).
//!
//! For each such body, solve its own contact subproblem exactly with every
//! partner held at its current velocity (minus this body's own reaction):
//! the cone-complementarity QP  min ½λᵀNλ + rᵀλ, λ ∈ K_μ, by accelerated
//! projected gradient (APGD with restart). The result is accepted only if it
//! is a *sticking* solution (relative velocity ~0 at every loaded row), where
//! the CCP coincides with the Coulomb LCP; otherwise PGS's impulses are kept
//! unchanged (genuine sliding is never altered). Accepted impulses are applied
//! to both bodies of each row (action = reaction).
//!
//! No settings change: PGS budget/tolerance are untouched; nothing runs when
//! PGS converged, so converged ticks are bit-identical.
use crate::{Body, Contact, V};

pub static ACCEPTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Catalog solves and PGS sweeps actually used (diagnostic).
pub static SOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// PGS sweeps between block passes while unconverged.
pub const BLOCK_EVERY: usize = 32;

const SAT: f64 = 0.999; // row counts as at the cone
const STICK_TOL: f64 = 1e-6; // m/s residual relative velocity at loaded rows
const ITERS: usize = 4000;

fn project(l: V, n: V, mu: f64) -> V {
    let ln = n.dot(&l);
    let t = l - n * ln;
    let tn = t.norm();
    if tn <= mu * ln {
        return l;
    }
    if mu * tn <= -ln {
        return V::zeros();
    }
    let ln2 = (ln + mu * tn) / (1. + mu * mu);
    n * ln2 + t * (mu * ln2 / tn)
}

/// Bodies (dynamic, index>0 with inverse_mass>0) having a touching loaded row
/// at the cone after an unconverged solve.
pub fn saturated_bodies(b: &[Body], contacts: &[Contact]) -> Vec<usize> {
    let mut hit = vec![false; b.len()];
    for c in contacts {
        if c.bias > 0. {
            continue;
        }
        let ln = c.normal.dot(&c.impulse);
        if ln <= 0. {
            continue;
        }
        let t = (c.impulse - c.normal * ln).norm();
        if t >= SAT * c.friction * ln {
            for &i in &c.pair {
                if b[i].inverse_mass > 0. {
                    hit[i] = true;
                }
            }
        }
    }
    (0..b.len()).filter(|&i| hit[i] && b[i].velocity.norm() <= CREEP && b[i].spin.norm() * 0.01 <= CREEP).collect()
}
/// M1 is quasi-static creep; impacts and tumbling keep PGS impulses (a stick
/// imposed on a fast body would push its full momentum into fixed-assumed
/// partners). 5 mm/s (linear, and spin × 1 cm) bounds the creep regime seen.
const CREEP: f64 = 0.005;

/// Returns true if a sticking solution was found and applied.
pub fn refine_body(b: &mut [Body], contacts: &mut [Contact], body: usize) -> bool {
    TRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // rows of this body (touching only), sign s: impulse on `body` is s*λ
    let rows: Vec<(usize, f64, V)> = contacts
        .iter()
        .enumerate()
        .filter(|(_, c)| c.bias <= 0. && (c.pair[0] == body || c.pair[1] == body) && c.pair[0] != c.pair[1])
        .map(|(i, c)| if c.pair[1] == body { (i, 1., c.arms[1]) } else { (i, -1., c.arms[0]) })
        .collect();
    if rows.is_empty() {
        return false;
    }
    let (im, ii) = (b[body].inverse_mass, b[body].inverse_inertia);
    // free velocities: remove current impulses of these rows from both sides
    let mut work: Vec<Body> = b.iter().map(|x| Body { velocity: x.velocity, spin: x.spin, inverse_mass: x.inverse_mass, inverse_inertia: x.inverse_inertia }).collect();
    for &(i, _, _) in &rows {
        let c = &contacts[i];
        c.apply(&mut work, -c.impulse);
    }
    // r_i: relative velocity (row convention d - a) with partners fixed, body free
    let r: Vec<V> = rows.iter().map(|&(i, _, _)| {
        let c = &contacts[i];
        let [a, d] = c.pair;
        work[d].speed(c.arms[1]) - work[a].speed(c.arms[0])
    }).collect();
    // N λ: body's Δv,Δw from λ, mapped back to every row (partners fixed)
    let nmul = |lam: &[V], out: &mut [V]| {
        let (mut f, mut tq) = (V::zeros(), V::zeros());
        for (k, &(_, s, arm)) in rows.iter().enumerate() {
            f += lam[k] * s;
            tq += arm.cross(&(lam[k] * s));
        }
        let (dv, dw) = (f * im, ii * tq);
        for (k, &(_, s, arm)) in rows.iter().enumerate() {
            out[k] = (dv + dw.cross(&arm)) * s;
        }
    };
    let n = rows.len();
    // Lipschitz bound by power iteration
    let mut x: Vec<V> = (0..n).map(|k| V::new(1., 0.3, 0.7) * (1. + k as f64 * 1e-3)).collect();
    let mut y = vec![V::zeros(); n];
    let mut lip = 0.;
    for _ in 0..30 {
        nmul(&x, &mut y);
        let nn: f64 = y.iter().map(|v| v.norm_squared()).sum::<f64>().sqrt();
        if nn == 0. { break; }
        lip = nn / x.iter().map(|v| v.norm_squared()).sum::<f64>().sqrt();
        for k in 0..n { x[k] = y[k] / nn; }
    }
    if !(lip > 0.) {
        return false;
    }
    let step = 1. / lip;
    let mu: Vec<f64> = rows.iter().map(|&(i, _, _)| contacts[i].friction).collect();
    let nrm: Vec<V> = rows.iter().map(|&(i, _, _)| contacts[i].normal).collect();
    let mut lam: Vec<V> = rows.iter().map(|&(i, _, _)| contacts[i].impulse).collect();
    let mut prev = lam.clone();
    let mut z = lam.clone();
    let mut th: f64 = 1.;
    let mut g = vec![V::zeros(); n];
    let obj = |l: &[V], nl: &[V]| -> f64 { (0..n).map(|k| 0.5 * l[k].dot(&nl[k]) + r[k].dot(&l[k])).sum() };
    for _ in 0..ITERS {
        nmul(&z, &mut g);
        for k in 0..n {
            lam[k] = project(z[k] - (g[k] + r[k]) * step, nrm[k], mu[k]);
        }
        let th2 = 0.5 * (-th * th + th * (th * th + 4.).sqrt());
        let beta = th * (1. - th) / (th * th + th2);
        // gradient-based restart
        let mut dot = 0.;
        for k in 0..n { dot += (g[k] + r[k]).dot(&(lam[k] - prev[k])); }
        if dot > 0. {
            z.clone_from(&lam);
            th = 1.;
        } else {
            for k in 0..n { z[k] = lam[k] + (lam[k] - prev[k]) * beta; }
            th = th2;
        }
        prev.clone_from(&lam);
    }
    // sticking check: relative velocity at loaded rows ~0, no closing elsewhere
    nmul(&lam, &mut g);
    let _ = obj;
    for k in 0..n {
        let v = g[k] + r[k];
        let ln = nrm[k].dot(&lam[k]);
        if ln > 0. {
            if v.norm() > STICK_TOL {
                return false;
            }
        } else if nrm[k].dot(&v) < -STICK_TOL {
            return false;
        }
    }
    for (k, &(i, _, _)) in rows.iter().enumerate() {
        let c = &mut contacts[i];
        let delta = lam[k] - c.impulse;
        c.apply(b, delta);
        c.impulse = lam[k];
    }
    ACCEPTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

/// Entry: call only when the global solve returned unconverged.
pub fn refine(b: &mut [Body], contacts: &mut [Contact]) -> usize {
    let mut n = 0;
    for body in saturated_bodies(b, contacts) {
        if refine_body(b, contacts, body) {
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::M;
    fn ground() -> Body { Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() } }
    fn cube(m: f64, h: f64) -> Body {
        let i = m * (2. * h) * (2. * h) / 6.;
        Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 1. / m, inverse_inertia: M::identity() / i }
    }
    fn row(a: usize, d: usize, arm: V, n: V, mu: f64) -> Contact {
        Contact { pair: [a, d], arms: [V::zeros(), arm], normal: n, friction: mu, impulse: V::zeros(), bias: 0. }
    }
    /// Box wedged between a 48° face (4 rows) and a 76° face (1 row), μ=0.5.
    /// Single-face equilibrium is impossible (48° > atan 0.5 = 26.6°); the
    /// wedge holds. One tick of gravity, then: limited PGS leaves it creeping,
    /// the block solve must bring it exactly to rest; a lone 48° face must
    /// still slide (block result rejected, PGS result kept bit-identical).
    fn scene(wedge: bool) -> (Vec<Body>, Vec<Contact>) {
        let (m, h, dt) = (4.8e-4, 0.004, 0.002);
        let mut b = vec![ground(), cube(m, h)];
        b[1].velocity = V::new(0., 0., -9.81 * dt);
        let t = 48f64.to_radians();
        let n1 = V::new(t.sin(), 0., t.cos()); // pushes +x/+z
        let mut c = vec![];
        let u = V::new(n1.z, 0., -n1.x);
        for (p, q) in [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)] {
            c.push(row(0, 1, -n1 * h + u * (p * h) + V::y() * (q * h), n1, 0.5));
        }
        if wedge {
            let t2 = 76f64.to_radians();
            let n2 = V::new(-t2.sin(), 0., t2.cos());
            c.push(row(0, 1, -n2 * h, n2, 0.5));
        }
        (b, c)
    }
    #[test]
    fn wedge_held_by_block_solve_slope_still_slides() {
        // wedge: PGS with a tiny budget, then refine
        let (mut b, mut c) = scene(true);
        let res = crate::solve(&mut b, &mut c, 3, 1e-12);
        assert!(res > 1e-12, "PGS should be unconverged in 3 sweeps");
        let before = b[1].velocity.norm() + b[1].spin.norm();
        assert!(refine_body(&mut b, &mut c, 1), "block solve must find the sticking solution");
        let after = b[1].velocity.norm() + b[1].spin.norm() * 0.004;
        assert!(after < 1e-6, "wedge must stick: v {} w {} (before {before})", b[1].velocity, b[1].spin);
        for k in &c { let ln = k.normal.dot(&k.impulse); assert!(ln >= -1e-15); assert!((k.impulse - k.normal * ln).norm() <= k.friction * ln * (1. + 1e-9) + 1e-15); }
        // lone slope: refine must not change the PGS result
        let (mut b, mut c) = scene(false);
        crate::solve(&mut b, &mut c, 3, 1e-12);
        let (v0, w0) = (b[1].velocity, b[1].spin);
        let imp: Vec<V> = c.iter().map(|k| k.impulse).collect();
        assert_eq!(refine_body(&mut b, &mut c, 1), false);
        assert_eq!((b[1].velocity, b[1].spin), (v0, w0));
        assert_eq!(c.iter().map(|k| k.impulse).collect::<Vec<_>>(), imp);
        assert!(v0.norm() > 1e-4, "slope must slide: {v0}");
    }
    /// Recorded s203 #21 subproblem (0.6.6 native 524768ea, tick 14001, 13 rows
    /// against 88393 at 48° and 30145p01 at 76°). The static LP finds a holding
    /// distribution at 0.86 of the cone; 0.6.6 PGS saturated 8–12 rows and crept.
    /// Body 21's free velocity (its rows' impulses removed) is re-solved with a
    /// fresh PGS of the production budget and then the block solve; #21 must
    /// end at rest relative to its fixed partners with every row in its cone.
    #[test]
    fn s203_b21_recorded_wedge_sticks() {
        let f: serde_json::Value = serde_json::from_str(include_str!("block_friction_s203_b21.json")).unwrap();
        // fixture is SI; the engine solves in mm (gravity 9810 mm/s^2), so
        // convert: lengths/velocities x1e3, inverse inertia x1e-6, impulses x1e3.
        let v3 = |x: &serde_json::Value| V::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap()) * 1e3;
        let w3 = |x: &serde_json::Value| V::new(x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap());
        let m3 = |x: &serde_json::Value| M::from_fn(|i, j| x[i][j].as_f64().unwrap()) * 1e-6;
        let ids: Vec<usize> = { let mut v: Vec<usize> = f["bodies"].as_object().unwrap().keys().map(|k| k.parse().unwrap()).collect(); v.sort(); v };
        let idx = |i: usize| ids.iter().position(|&x| x == i).unwrap();
        let mut b: Vec<Body> = ids.iter().map(|i| { let x = &f["bodies"][i.to_string()];
            Body { velocity: v3(&x["velocity"]), spin: w3(&x["spin"]), inverse_mass: x["inverse_mass"].as_f64().unwrap(), inverse_inertia: m3(&x["inverse_inertia"]) } }).collect();
        let me = idx(21);
        let mut c: Vec<Contact> = f["rows"].as_array().unwrap().iter().map(|r| Contact {
            pair: [idx(r["pair"][0].as_u64().unwrap() as usize), idx(r["pair"][1].as_u64().unwrap() as usize)],
            arms: [v3(&r["arms"][0]), v3(&r["arms"][1])], normal: w3(&r["normal"]), friction: r["friction"].as_f64().unwrap(),
            impulse: v3(&r["impulse"]), bias: 0. }).collect();
        // partners fixed (static): only #21 is dynamic in this subproblem
        for (k, x) in b.iter_mut().enumerate() { if k != me { x.inverse_mass = 0.; x.inverse_inertia = M::zeros(); x.velocity = V::zeros(); x.spin = V::zeros(); } }
        // remove the recorded impulses from #21 -> its free (gravity-loaded) velocity
        for k in &c { let s = if k.pair[1] == me { 1. } else { -1. }; let arm = k.arms[if s > 0. { 1 } else { 0 }];
            let (im, ii) = (b[me].inverse_mass, b[me].inverse_inertia);
            b[me].velocity -= k.impulse * (s * im); b[me].spin -= ii * arm.cross(&(k.impulse * s)); }
        let rel = |b: &[Body], c: &[Contact]| c.iter().map(|k| (b[k.pair[1]].speed(k.arms[1]) - b[k.pair[0]].speed(k.arms[0])).norm()).fold(0f64, f64::max);
        {
            // ingredient probe: same rows and free velocity, COLD (no warm impulses)
            let (mut bc, mut cc) = (b.iter().map(|x| Body { ..*x }).collect::<Vec<_>>(), c.clone());
            for k in cc.iter_mut() { k.impulse = V::zeros(); }
            let r = crate::solve(&mut bc, &mut cc, 512, 1e-6);
            eprintln!("s203 #21 cold PGS(512): residual {r:.3e} body |v| {:.3e} mm/s |w| {:.3e}", bc[me].velocity.norm(), bc[me].spin.norm());
        }
        crate::solve(&mut b, &mut c, 512, 1e-6);
        let pgs_slip = rel(&b, &c);
        eprintln!("s203 #21 warm PGS(512): body |v| {:.3e} mm/s |w| {:.3e}", b[me].velocity.norm(), b[me].spin.norm());
        assert!(refine_body(&mut b, &mut c, me), "block solve must find the static solution (PGS slip {pgs_slip})");
        let slip = rel(&b, &c);
        assert!(slip < 1e-6, "#21 must stick: max row speed {slip} m/s (PGS left {pgs_slip})");
        for k in &c { let ln = k.normal.dot(&k.impulse); assert!(ln >= -1e-15); assert!((k.impulse - k.normal * ln).norm() <= k.friction * ln * (1. + 1e-9) + 1e-15); }
        eprintln!("s203 #21: PGS(512) max row speed {pgs_slip:.3e} m/s -> block {slip:.3e}");
    }
}
