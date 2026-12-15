#[cfg(test)]
mod annular_checks;
pub mod arm;
mod cold_static;
pub mod collision;
#[cfg(test)]
mod contact_checks;
mod narrow_profile;
#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod impulse_ledger;
pub mod pile;
mod rolling;
mod patch_friction;
pub mod settlement;
mod static_manifold;
mod support_witness;
pub mod tube;
use rapier3d::na::{Matrix3, Vector3};
type V = Vector3<f64>;
type M = Matrix3<f64>;
#[cfg(all(test, feature="python"))]
use crate::pile::python::target52::stage_accounting as stage;

// A cached separating axis can become degenerate as thin convex faces slide.
// Recompute suspicious contacts from scratch, retaining any genuine overlap.
fn refresh_deep_pair(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    relative: &rapier3d::na::Isometry3<f32>,
    manifolds: &mut Vec<rapier3d::parry::query::ContactManifold<(), V>>,
    workspace: &mut Option<rapier3d::parry::query::ContactManifoldsWorkspace>,
) {
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
    if manifolds
        .iter()
        .any(|m| m.points.iter().any(|p| p.dist < -0.03))
    {
        manifolds.clear();
        *workspace = None;
        DefaultQueryDispatcher
            .contact_manifolds(
                relative,
                first.as_ref(),
                second.as_ref(),
                0.,
                manifolds,
                workspace,
            )
            .unwrap();
    }
}

/// Use the same narrow phase for correction and admission: closest-point
/// queries can disagree with clipped face manifolds on thin compound walls.
fn deepest_contact(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    deepest_contact_with_annuli(
        first,
        second,
        &collision::Annuli::new(),
        &collision::Annuli::new(),
        relative,
    )
}
fn deepest_contact_with_annuli(
    first: &rapier3d::parry::shape::SharedShape,
    second: &rapier3d::parry::shape::SharedShape,
    first_annuli: &collision::Annuli,
    second_annuli: &collision::Annuli,
    relative: &rapier3d::na::Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    use rapier3d::parry::query::{
        ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher,
    };
    let mut manifolds = Vec::<ContactManifold<(), V>>::new();
    DefaultQueryDispatcher
        .contact_manifolds(
            &relative.cast(),
            first.as_ref(),
            second.as_ref(),
            0.,
            &mut manifolds,
            &mut None,
        )
        .unwrap();
    tube::refine(
        first,
        second,
        first_annuli,
        second_annuli,
        &relative.cast(),
        0.,
        &mut manifolds,
    );
    let mut result = None;
    let mut deepest = 0.;
    for m in manifolds {
        let local = m.subshape_pos1.unwrap_or_default();
        for point in m.points {
            if point.dist < deepest {
                deepest = point.dist;
                result = Some((
                    -f64::from(deepest),
                    (local.rotation * m.local_n1).cast::<f64>().normalize(),
                    (local * point.local_p1).cast::<f64>(),
                ));
            }
        }
    }
    result
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub struct Body {
    pub velocity: V,
    pub spin: V,
    pub inverse_mass: f64,
    pub inverse_inertia: M,
}

impl Body {
    fn speed(&self, r: V) -> V {
        self.velocity + self.spin.cross(&r)
    }
    fn apply(&mut self, r: V, impulse: V) {
        self.velocity += impulse * self.inverse_mass;
        self.spin += self.inverse_inertia * r.cross(&impulse);
    }
    fn response(&self, r: V) -> M {
        let x = r.cross_matrix();
        M::identity() * self.inverse_mass - x * self.inverse_inertia * x
    }
}

#[derive(Clone)]
pub struct Contact {
    pub pair: [usize; 2],
    pub arms: [V; 2],
    pub normal: V,
    pub friction: f64,
    pub impulse: V,
    /// Speculative closing allowance (gap / dt) for a not-yet-touching
    /// witness; 0 for every touching contact, leaving its equation unchanged.
    pub bias: f64,
    /// Rapier `contact_cfm_factor` for the normal row; exactly 1 = rigid and
    /// leaves the equation unchanged (squeeze softening sets it, pile.rs).
    pub cfm: f64,
}

impl Contact {
    fn apply(&self, b: &mut [Body], delta: V) {
        b[self.pair[0]].apply(self.arms[0], -delta);
        b[self.pair[1]].apply(self.arms[1], delta);
    }
}

/// World-space impulses persist between calls. Normals point from A to B.
/// Returns the last maximum impulse update so callers can detect nonconvergence.
pub fn solve(b: &mut [Body], contacts: &mut [Contact], limit: usize, tolerance: f64) -> f64 {
    solve_with(b, contacts, limit, tolerance, true, |_| 0.)
}

fn solve_with(
    b: &mut [Body],
    contacts: &mut [Contact],
    limit: usize,
    tolerance: f64,
    warm_start: bool,
    mut extra: impl FnMut(&mut [Body]) -> f64,
) -> f64 {
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveBegin{limit,tolerance,warm_start,contacts:contacts.len()},||(&*b,stage::ContactView(contacts)));
    let mut factors = Vec::with_capacity(contacts.len());
    for c in contacts.iter() {
        let [a, d] = c.pair;
        let [r, s] = c.arms;
        let k = b[a].response(r) + b[d].response(s);
        let n = c.normal;
        let kn = n.dot(&(k * n));
        // Trace bounds the largest eigenvalue in the tangent plane.
        factors.push((k, 1. / kn, 1. / (k.trace() - kn)));
        if warm_start {
            c.apply(b, c.impulse);
        }
    }
    let mut residual = f64::INFINITY;
    for _ in 0..limit {
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepBegin,||());
        residual = extra(b);
        for (c, (k, m, t)) in contacts.iter_mut().zip(&factors) {
            let [a, d] = c.pair;
            let [r, s] = c.arms;
            let n = c.normal;
            let v = b[d].speed(s) - b[a].speed(r);
            let old = n.dot(&c.impulse);
            let load = if c.cfm < 1. {
                (c.cfm * (old - (n.dot(&v) + c.bias) * m)).max(0.)
            } else {
                (old - (n.dot(&v) + c.bias) * m).max(0.)
            };
            let slip = v + k * n * (load - old);
            let trial = c.impulse - slip * (*t);
            let tangent = trial - n * n.dot(&trial);
            let radius = if c.bias > 0. { 0. } else { c.friction * load };
            let next = n * load
                + if tangent.norm_squared() > radius * radius {
                    tangent.normalize() * radius
                } else {
                    tangent
                };
            let delta = next - c.impulse;
            c.apply(b, delta);
            c.impulse = next;
            residual = residual.max(delta.norm_squared());
        }
        #[cfg(all(test, feature="python"))]
        stage::record(stage::Event::SweepEnd{max_update_squared:residual},||());
        if residual <= tolerance * tolerance {
            break;
        }
    }
    let returned_update_norm=residual.sqrt();
    #[cfg(all(test, feature="python"))]
    stage::record(stage::Event::SolveEnd{returned_update_norm},||(&*b,stage::ContactView(contacts)));
    returned_update_norm
}

/// Catalog-pile variant of `solve_with` with patch friction (patch_friction.rs).
/// Rows belonging to a patch must carry friction 0; the patches supply their
/// tangential and torsional friction after each normal sweep. The robot path
/// never calls this, so its arithmetic is untouched.
fn solve_with_patches(
    b: &mut [Body],
    contacts: &mut [Contact],
    patches: &mut [patch_friction::Patch],
    limit: usize,
    tolerance: f64,
    mut extra: impl FnMut(&mut [Body]) -> f64,
) -> f64 {
    let mut factors = Vec::with_capacity(contacts.len());
    for c in contacts.iter() {
        let [a, d] = c.pair;
        let [r, s] = c.arms;
        let k = b[a].response(r) + b[d].response(s);
        let n = c.normal;
        let kn = n.dot(&(k * n));
        factors.push((k, 1. / kn, 1. / (k.trace() - kn)));
        c.apply(b, c.impulse);
    }
    patch_friction::warm_start(patches, b);
    let mut residual = f64::INFINITY;
    for _ in 0..limit {
        residual = extra(b);
        for (c, (k, m, t)) in contacts.iter_mut().zip(&factors) {
            let [a, d] = c.pair;
            let [r, s] = c.arms;
            let n = c.normal;
            let v = b[d].speed(s) - b[a].speed(r);
            let old = n.dot(&c.impulse);
            let load = if c.cfm < 1. {
                (c.cfm * (old - (n.dot(&v) + c.bias) * m)).max(0.)
            } else {
                (old - (n.dot(&v) + c.bias) * m).max(0.)
            };
            let slip = v + k * n * (load - old);
            let trial = c.impulse - slip * (*t);
            let tangent = trial - n * n.dot(&trial);
            let radius = if c.bias > 0. { 0. } else { c.friction * load };
            let next = n * load
                + if tangent.norm_squared() > radius * radius {
                    tangent.normalize() * radius
                } else {
                    tangent
                };
            let delta = next - c.impulse;
            c.apply(b, delta);
            c.impulse = next;
            residual = residual.max(delta.norm_squared());
        }
        residual = residual.max(patch_friction::sweep(patches, contacts, b));
        if residual <= tolerance * tolerance {
            break;
        }
    }
    residual.sqrt()
}

#[test]
fn soft_squeeze_rows_release_without_ejection_and_stay_bounded() {
    // PURE regression for 0.6.8 squeeze softening (pile.rs). A light body
    // (0.1 g) wedged between two static walls, 50 um into each, with
    // off-centre rows (a lever, as s110's 3070bph1 between 0904 walls).
    // Soft rows: Rapier ERP/CFM at 700 Hz, h = 2 ms, cold start.
    let dt = 0.002;
    let w = 700. * std::f64::consts::TAU;
    let erp_inv_dt = w / (dt * w + 10.);
    let ie = 1. / (dt * erp_inv_dt) - 1.;
    let cfm = 1. / (1. + ie * ie / ((1. + ie) * 100.));
    let bias = ((-0.05 + 0.001) * erp_inv_dt).clamp(-10., 0.);
    let fixed = || Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() };
    let mut b = [fixed(), fixed(), Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 1e4, inverse_inertia: M::identity() * 1e4 }];
    let row = |pair: [usize; 2], normal: V, arm: V| Contact { pair, arms: [V::zeros(), arm], normal, friction: 0.5, impulse: V::zeros(), bias, cfm };
    let mut c = [row([0, 2], V::x(), V::new(-4., 1., 0.)), row([1, 2], -V::x(), V::new(4., -3., 0.))];
    // Cold start (the release that ejected s110 at 4.5 m/s from a warm start).
    solve(&mut b, &mut c, 512, 1e-6);
    let v = b[2].velocity.norm();
    assert!(v.is_finite() && v <= 10. + 1e-6, "release speed {v} mm/s exceeds the 10 mm/s corrective cap");
    // An s65-style jam held for 200 ticks with warm starts stays finite and
    // bounded (the rigid wedge grew ~x1.3 per tick and exploded).
    let mut peaks = Vec::new();
    for _ in 0..200 {
        b[2].velocity += V::new(0., 0., -9810. * dt);
        solve(&mut b, &mut c, 512, 1e-6);
        peaks.push(c.iter().map(|r| r.impulse.norm()).fold(0., f64::max));
        assert!(b[2].velocity.iter().all(|x| x.is_finite()));
    }
    // Held by friction: loads settle well under squeeze v2's bound (100x the
    // body's static weight per step) and do not grow tick over tick.
    let weight = 1e-4 * 9810. * dt;
    let (early, late) = (peaks[..100].iter().cloned().fold(0., f64::max), peaks[100..].iter().cloned().fold(0., f64::max));
    assert!(late < 100. * weight, "soft wedge load {late} above the squeeze bound");
    assert!(late <= early * 1.05, "soft wedge load still growing: {early} -> {late}");
}

#[test]
fn speculative_bias_only_stops_overshoot() {
    // F2: a contact 1 mm ahead with dt 2 ms allows closing at 500 mm/s.
    for (incoming, expected) in [(-300., -300.), (-1500., -500.), (200., 200.)] {
        let mut b = [
            Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() },
            Body { velocity: V::new(40., 0., incoming), spin: V::zeros(), inverse_mass: 1., inverse_inertia: M::identity() },
        ];
        let mut c = [Contact {
            pair: [0, 1],
            arms: [V::zeros(); 2],
            normal: V::z(),
            friction: 0.5,
            impulse: V::zeros(),
            bias: 1. / 0.002,
            cfm: 1.,
        }];
        solve(&mut b, &mut c, 64, 1e-12);
        assert!((b[1].velocity.z - expected).abs() < 1e-9, "{incoming}: {}", b[1].velocity);
        // No pull (non-negative load) and no friction before actual contact.
        assert!(c[0].impulse.z >= 0.);
        assert!(c[0].impulse.xy().norm() == 0.);
    }
}

#[test]
fn stick_slide_release() {
    let mut b = [
        Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: 0.,
            inverse_inertia: M::zeros(),
        },
        Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: 1.,
            inverse_inertia: M::identity(),
        },
    ];
    let mut c = [Contact {
        pair: [0, 1],
        arms: [V::zeros(); 2],
        normal: V::z(),
        friction: 0.5,
        impulse: V::zeros(),
        bias: 0.,
        cfm: 1.,
    }];
    for (incoming, expected) in [
        (V::new(0.2, 0., -1.), V::zeros()),
        (V::new(3., 4., -2.), V::new(2.4, 3.2, 0.)),
        (V::z(), V::z()),
    ] {
        b[1].velocity = incoming;
        assert!(solve(&mut b, &mut c, 64, 1e-12) < 1e-11);
        assert!((b[1].velocity - expected).norm() < 1e-10);
    }
}
