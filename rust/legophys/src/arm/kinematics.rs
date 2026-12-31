//! Native arm kinematics for planning: site FK and damped-least-squares IK.
//! Pure functions of the loaded arm model; never touch simulation state.
//! Units: millimetres and radians (Python converts to metres).
use super::Pose;
use crate::V;
use rapier3d::na::{Matrix3, Rotation3, SMatrix, SVector};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// World pose of a site rigidly attached to `link` at `local`.
pub fn site(frames: &[Pose; 6], link: usize, local: &Pose) -> Pose {
    frames[link] * local
}

pub struct IkRequest {
    pub link: usize,
    pub local: Pose,
    pub position: V,
    pub desired: Matrix3<f64>,
    pub seed: [f64; 6],
    pub position_tolerance: f64,
    pub rotation_tolerance: f64,
    /// Rotation error weight (mm per rad), as robot_sim.ik's 0.06 m.
    pub rotation_weight: f64,
    pub iterations: usize,
    pub restarts: usize,
}

/// What the kinematics need of a loaded arm: each link's place in the one before, the joints' limits, where the arm stands.
pub struct Chain {
    pub links: [Pose; 6],
    pub limits: [[f64; 2]; 6],
    pub base: V,
}

impl Chain {
    fn turn(&self, joint: usize, angle: f64) -> Pose {
        let [lo, hi] = self.limits[joint];
        Pose::rotation(V::z() * angle.clamp(lo, hi))
    }
}

/// Same algorithm as so101.robot_sim.RobotSimulation.ik: 5 arm joints (the
/// gripper joint keeps the seed value), DLS step J^T (J J^T + 1e-5 I)^-1 e
/// with step norm clamped to 0.15 rad, joints clipped to limits -/+ 0.01,
/// deterministic restarts uniform in 0.8 x limits. Jacobian is central
/// finite differences of the native FK (h = 1e-6 rad).
/// Returns (q, position error mm, rotation error rad, converged).
///
/// A planner asks mostly for what cannot be reached, and then every restart runs to its end. They are independent, so up to
/// `threads` threads share them. Only the links behind a turned joint are placed again, by the same products as
/// `Arm::frames`. Neither changes a bit of the answer.
pub fn ik(chain: &Chain, r: &IkRequest, threads: usize) -> ([f64; 6], f64, f64, bool) {
    let limits = chain.limits;
    let miss = |mut p: Pose| -> (SVector<f64, 6>, f64, f64) {
        p.translation.vector += chain.base;
        let p = p * r.local;
        let ep = r.position - p.translation.vector;
        let cur = p.rotation.to_rotation_matrix().into_inner();
        let er = Rotation3::from_matrix_unchecked(r.desired * cur.transpose()).scaled_axis();
        let e = SVector::<f64, 6>::new(ep.x, ep.y, ep.z, r.rotation_weight * er.x, r.rotation_weight * er.y, r.rotation_weight * er.z);
        (e, ep.norm(), er.norm())
    };
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut starts = vec![r.seed; r.restarts + 1];
    for q in &mut starts[1..] {
        for j in 0..5 {
            let [lo, hi] = limits[j];
            q[j] = lo * 0.8 + (hi * 0.8 - lo * 0.8) * next();
        }
    }
    let attempt = |mut q: [f64; 6]| -> ([f64; 6], f64, f64, bool) {
        let mut best = (r.seed, f64::INFINITY, f64::INFINITY);
        for _ in 0..r.iterations {
            let turns: [Pose; 6] = std::array::from_fn(|i| chain.turn(i, q[i]));
            let mut p = Pose::identity();
            let frames: [Pose; 6] = std::array::from_fn(|i| {
                p = p * chain.links[i] * turns[i];
                p
            });
            let turned = |j: usize, angle: f64| -> Pose {
                if j > r.link {
                    return frames[r.link];
                }
                let mut p = if j == 0 { Pose::identity() } else { frames[j - 1] };
                for i in j..=r.link {
                    p = p * chain.links[i] * if i == j { chain.turn(j, angle) } else { turns[i] };
                }
                p
            };
            let (e, ep, er) = miss(frames[r.link]);
            if ep < best.1 || (ep == best.1 && er < best.2) {
                best = (q, ep, er);
            }
            if ep < r.position_tolerance && er < r.rotation_tolerance {
                return (q, ep, er, true);
            }
            let mut jac = SMatrix::<f64, 6, 5>::zeros();
            for j in 0..5 {
                let h = 1e-6;
                let col = (miss(turned(j, q[j] - h)).0 - miss(turned(j, q[j] + h)).0) / (2. * h);
                jac.set_column(j, &col);
            }
            let m = jac * jac.transpose() + SMatrix::<f64, 6, 6>::identity() * 1e-5;
            let Some(inv) = m.try_inverse() else { break };
            let mut d = jac.transpose() * (inv * e);
            let norm = d.norm();
            if norm > 0.15 {
                d *= 0.15 / norm;
            }
            for j in 0..5 {
                let [lo, hi] = limits[j];
                q[j] = (q[j] + d[j]).clamp(lo + 0.01, hi - 0.01);
            }
        }
        (best.0, best.1, best.2, false)
    };
    let mut best = attempt(starts[0]);
    if best.3 {
        return best;
    }
    // The answer is that of the attempts one after the other: the first that arrives, or else the best, the first of equals.
    let (arrived, rest) = (AtomicUsize::new(usize::MAX), &starts[1..]);
    let ends: Vec<OnceLock<([f64; 6], f64, f64, bool)>> = rest.iter().map(|_| OnceLock::new()).collect();
    crate::helpers::each(threads, rest.len(), || (), |i| {
        if i < arrived.load(Ordering::Relaxed) {
            let end = attempt(rest[i]);
            if end.3 {
                arrived.fetch_min(i, Ordering::Relaxed);
            }
            let _ = ends[i].set(end);
        }
    });
    for end in ends.iter().map_while(OnceLock::get) {
        if end.3 {
            return *end;
        }
        if end.1 < best.1 || (end.1 == best.1 && end.2 < best.2) {
            best = *end;
        }
    }
    best
}

/// The algorithm without the two shortcuts, to test against.
#[cfg(test)]
fn plain_ik(fk: impl Fn([f64; 6]) -> [Pose; 6], limits: [[f64; 2]; 6], r: &IkRequest) -> ([f64; 6], f64, f64, bool) {
    let error = |q: [f64; 6]| -> (SVector<f64, 6>, f64, f64) {
        let p = site(&fk(q), r.link, &r.local);
        let ep = r.position - p.translation.vector;
        let cur = p.rotation.to_rotation_matrix().into_inner();
        let er = Rotation3::from_matrix_unchecked(r.desired * cur.transpose()).scaled_axis();
        let e = SVector::<f64, 6>::new(ep.x, ep.y, ep.z, r.rotation_weight * er.x, r.rotation_weight * er.y, r.rotation_weight * er.z);
        (e, ep.norm(), er.norm())
    };
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut best = (r.seed, f64::INFINITY, f64::INFINITY);
    for attempt in 0..=r.restarts {
        let mut q = r.seed;
        if attempt > 0 {
            for j in 0..5 {
                let [lo, hi] = limits[j];
                q[j] = lo * 0.8 + (hi * 0.8 - lo * 0.8) * next();
            }
        }
        for _ in 0..r.iterations {
            let (e, ep, er) = error(q);
            if ep < best.1 || (ep == best.1 && er < best.2) {
                best = (q, ep, er);
            }
            if ep < r.position_tolerance && er < r.rotation_tolerance {
                return (q, ep, er, true);
            }
            let mut jac = SMatrix::<f64, 6, 5>::zeros();
            for j in 0..5 {
                let h = 1e-6;
                let (mut a, mut b) = (q, q);
                a[j] += h;
                b[j] -= h;
                let col = (error(b).0 - error(a).0) / (2. * h);
                jac.set_column(j, &col);
            }
            let m = jac * jac.transpose() + SMatrix::<f64, 6, 6>::identity() * 1e-5;
            let Some(inv) = m.try_inverse() else { break };
            let mut d = jac.transpose() * (inv * e);
            let norm = d.norm();
            if norm > 0.15 {
                d *= 0.15 / norm;
            }
            for j in 0..5 {
                let [lo, hi] = limits[j];
                q[j] = (q[j] + d[j]).clamp(lo + 0.01, hi - 0.01);
            }
        }
    }
    (best.0, best.1, best.2, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An arm about as long as the robot's: a pan axis, three that bend in one plane, one that rolls.
    fn chain() -> Chain {
        let bend = std::f64::consts::FRAC_PI_2;
        let link = |x: f64, y: f64, z: f64, turn: V| Pose::new(V::new(x, y, z), turn);
        Chain {
            links: [
                link(0., 0., 60., V::zeros()),
                link(30., 0., 50., V::x() * bend),
                link(0., 115., 10., V::zeros()),
                link(0., 135., 0., V::zeros()),
                link(0., 60., 0., -V::x() * bend),
                link(20., 0., 20., V::y() * 0.3),
            ],
            limits: [[-1.9, 1.9], [-1.7, 1.7], [-1.7, 1.7], [-1.6, 1.6], [-2.7, 2.8], [-0.2, 1.7]],
            base: V::new(-3., 7., 11.),
        }
    }

    #[test]
    fn shortcuts_change_no_bit() {
        let chain = chain();
        let fk = |q: [f64; 6]| -> [Pose; 6] {
            let mut p = Pose::identity();
            std::array::from_fn(|i| {
                let [lo, hi] = chain.limits[i];
                p = p * chain.links[i] * Pose::rotation(V::z() * q[i].clamp(lo, hi));
                let mut placed = p;
                placed.translation.vector += chain.base;
                placed
            })
        };
        let (mut found, mut none) = (0, 0);
        for i in 0..60 {
            let part = |k: usize| ((i * 37 + k * 101) % 97) as f64 / 97.;
            let q: [f64; 6] = std::array::from_fn(|k| chain.limits[k][0] + part(k) * (chain.limits[k][1] - chain.limits[k][0]));
            let local = Pose::new(V::new(0., 0., -96.), V::zeros());
            let link = if i % 7 == 0 { 2 } else { 4 };
            let mut goal = site(&fk(q), link, &local);
            goal.translation.vector += V::new(1., 0.5, -1.) * if i % 3 == 0 { 0. } else { 40. * part(7) };
            let request = IkRequest {
                link,
                local,
                position: goal.translation.vector,
                desired: goal.rotation.to_rotation_matrix().into_inner(),
                seed: [0.; 6],
                position_tolerance: 0.2,
                rotation_tolerance: 0.01,
                rotation_weight: 60.,
                iterations: 180,
                restarts: 11,
            };
            let (a, b) = (ik(&chain, &request, 1 + i % 4), plain_ik(fk, chain.limits, &request));
            let bits = |x: ([f64; 6], f64, f64, bool)| (x.0.map(f64::to_bits), x.1.to_bits(), x.2.to_bits(), x.3);
            assert_eq!(bits(a), bits(b), "request {i}");
            if a.3 { found += 1 } else { none += 1 }
        }
        assert!(found > 5 && none > 5, "{found} {none}");
    }
}
