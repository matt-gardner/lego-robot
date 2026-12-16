//! Native arm kinematics for planning: site FK and damped-least-squares IK.
//! Pure functions of the loaded arm model; never touch simulation state.
//! Units: millimetres and radians (Python converts to metres).
use super::Pose;
use crate::V;
use rapier3d::na::{Matrix3, Rotation3, SMatrix, SVector};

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

/// Same algorithm as so101.robot_sim.RobotSimulation.ik: 5 arm joints (the
/// gripper joint keeps the seed value), DLS step J^T (J J^T + 1e-5 I)^-1 e
/// with step norm clamped to 0.15 rad, joints clipped to limits -/+ 0.01,
/// deterministic restarts uniform in 0.8 x limits. Jacobian is central
/// finite differences of the native FK (h = 1e-6 rad).
/// Returns (q, position error mm, rotation error rad, converged).
pub fn ik(fk: impl Fn([f64; 6]) -> [Pose; 6], limits: [[f64; 2]; 6], r: &IkRequest) -> ([f64; 6], f64, f64, bool) {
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
