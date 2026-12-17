//! Exact two-row unilateral normal subproblem, with tangential/torque impulses
//! held fixed. No compliance, regularization, cache clearing or extra sweeps.
use super::*;

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static TEST_COUNTS: std::cell::Cell<[usize;2]> = const { std::cell::Cell::new([0,0]) };
    static TEST_PROJECT_WARM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn project_warm_config(enabled: bool) { TEST_PROJECT_WARM.with(|v|v.set(enabled)); }
#[cfg(test)]
pub(super) fn project_warm_enabled() -> bool { TEST_PROJECT_WARM.with(|v|v.get()) && enabled() }
#[cfg(test)]
pub(super) fn projected_warm(normal: V, previous: V) -> V {
    normal*normal.dot(&previous).max(0.)
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    { TEST_ENABLED.with(|v| v.get()) }
    #[cfg(not(test))]
    { true }
}

#[cfg(test)]
pub(super) fn test_config(enabled: bool) -> [usize;2] {
    TEST_ENABLED.with(|v| v.set(enabled));
    TEST_COUNTS.with(|v| v.replace([0,0]))
}

#[cfg(all(test, feature = "python"))]
pub(super) fn inspection_flags()->(bool,[usize;2],bool){
    (enabled(),TEST_COUNTS.with(|v|v.get()),TEST_PROJECT_WARM.with(|v|v.get()))
}

// Test-only original-row verification, preserving normal-block counters/state.
#[cfg(all(test, feature = "python"))]
pub(super) fn without_block<T>(f:impl FnOnce()->T)->T{
    struct Restore(bool);
    impl Drop for Restore{fn drop(&mut self){TEST_ENABLED.with(|v|v.set(self.0));}}
    let _restore=Restore(TEST_ENABLED.with(|v|v.replace(false)));f()
}

fn lcp(k: [[f64; 2]; 2], b: [f64; 2]) -> Option<[f64; 2]> {
    if !k.iter().flatten().chain(b.iter()).all(|v| v.is_finite())
        || k[0][0] <= 0. || k[1][1] <= 0. {
        return None;
    }
    let det = k[0][0]*k[1][1]-k[0][1]*k[1][0];
    if det <= 0. || !det.is_finite() {
        return None;
    }
    // Enumerate the four normal active sets, not friction regimes. This is
    // Signorini complementarity, not an associated friction-cone minimizer.
    let both = [(k[0][1]*b[1]-k[1][1]*b[0])/det,
                (k[1][0]*b[0]-k[0][0]*b[1])/det];
    if both.iter().all(|v| v.is_finite() && *v >= 0.) {
        return Some(both);
    }
    let first = -b[0]/k[0][0];
    if first >= 0. && k[1][0]*first+b[1] >= 0. {
        return Some([first,0.]);
    }
    let second = -b[1]/k[1][1];
    if second >= 0. && k[0][1]*second+b[0] >= 0. {
        return Some([0.,second]);
    }
    (b[0] >= 0. && b[1] >= 0.).then_some([0.,0.])
}

fn cross(a: &Row, b: &Row, body: &Body) -> f64 {
    let linear = b.normal * body.inverse_mass;
    let spin = body.inverse_inertia * b.arm.cross(&b.normal);
    let arm_response = b.response.transpose() * b.normal;
    a.normal.dot(&(linear + spin.cross(&a.arm) + a.jac*arm_response))
}

pub(super) fn pair(a: &mut Row, b: &mut Row, body: &mut Body, dq: &mut Q) -> f64 {
    #[cfg(test)]
    TEST_COUNTS.with(|v| { let mut n=v.get(); n[0]+=1; v.set(n); });
    let k = [[a.normal.dot(&(a.k*a.normal)), cross(a,b,body)],
             [cross(b,a,body), b.normal.dot(&(b.k*b.normal))]];
    let old = [a.normal.dot(&a.impulse), b.normal.dot(&b.impulse)];
    let velocity = [a.normal.dot(&(body.speed(a.arm)-a.jac * *dq))+a.approach_speed,
                    b.normal.dot(&(body.speed(b.arm)-b.jac * *dq))+b.approach_speed];
    let rhs = [velocity[0]-k[0][0]*old[0]-k[0][1]*old[1],
               velocity[1]-k[1][0]*old[0]-k[1][1]*old[1]];
    let Some(next) = lcp(k, rhs) else { return 0.; };
    #[cfg(test)]
    TEST_COUNTS.with(|v| { let mut n=v.get(); n[1]+=1; v.set(n); });
    let mut residual = 0f64;
    for (row, change) in [(a,next[0]-old[0]),(b,next[1]-old[1])] {
        let impulse = row.normal*change;
        body.apply(row.arm, impulse);
        *dq -= row.response.transpose()*impulse;
        row.impulse += impulse;
        residual = residual.max(impulse.norm_squared());
    }
    // The following ordinary scalar row updates restore Coulomb/rolling/twist
    // bounds if normal-load reduction changed a bound. Their law is unchanged.
    residual
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "follow-up: touching-pair block removes the m13 close jitter but dropped the brick on release-ensemble member 1; not enabled"]
    fn sweep_solves_a_touching_opposing_jaw_pair_exactly() {
        // A light body squeezed between touching jaw rows (link 4 / link 5, both gap 0) with the gripper closing.
        // The sweep solves them as the exact 2x2 Signorini block (full arm+body response incl. the cross term
        // through the body), so ONE sweep leaves both rows complementary. Before (coordinator, s63/m13), touching
        // pairs were skipped by the block and left to scalar Gauss-Seidel (arm worlds run paired = false), which
        // shuttles a light body between the jaws and needed ~2000 sweeps to converge; the residual closing speed
        // was then removed by a post-solve velocity stabilization outside the solve (since deleted).
        // 1-D: Jacobians and levers along the normal, so friction/torsion/rolling stay zero.
        let body = Body { velocity:V::zeros(),spin:V::zeros(),inverse_mass:50.,inverse_inertia:M::identity()*0.2 };
        let mut ja = Jacobian::zeros();
        let mut jb = Jacobian::zeros();
        ja[(0,4)]=0.1;                 // fixed jaw: carried by wrist_roll here, any joint works
        jb[(0,5)]=-0.1;                // moving jaw (gripper joint)
        let a = row(V::x(),V::new(-2.,0.,0.),ja,&body,0.,4);
        let b = row(-V::x(),V::new(2.,0.,0.),jb,&body,0.,5);
        assert!(a.gap <= 0.005 && b.gap <= 0.005, "both rows touching");
        let mut rows = vec![a, b];
        let mut bodies = vec![Body { velocity:V::zeros(),spin:V::zeros(),inverse_mass:0.,inverse_inertia:M::zeros() }, body];
        let mut dq = Q::new(0.,0.,0.,0.,-30.,40.);   // jaws closing on the body from both sides
        let before = test_config(true);
        super::super::row_sweep::sweep(&mut rows,&mut dq,&mut bodies,false,false);
        let after = test_config(true);
        assert!(after[1] > before[1], "the touching pair must take the exact block");
        for r in &rows {
            let load = r.normal.dot(&r.impulse);
            let slack = r.normal.dot(&(bodies[1].speed(r.arm)-r.jac*dq))+r.approach_speed;
            assert!(load > 0., "squeezed row carries load");
            assert!(slack >= -1e-9 && (load*slack).abs() < 1e-9, "one sweep: complementary (load {load}, slack {slack})");
        }
    }

    fn check(k: [[f64;2];2], b: [f64;2], expected: [f64;2]) {
        let x = lcp(k,b).unwrap();
        for i in 0..2 {
            let slack = k[i][0]*x[0]+k[i][1]*x[1]+b[i];
            assert!(x[i] >= 0. && slack >= -1e-10);
            assert!((x[i]-expected[i]).abs() < 1e-8);
            assert!((x[i]*slack).abs() < 1e-9);
        }
    }

    #[test]
    fn projected_speculative_warm_start_is_the_current_admissible_cone() {
        let n=V::new(0.6,0.8,0.);
        let old=V::new(3.,4.,7.);
        let projected=projected_warm(n,old);
        assert_eq!(projected,V::new(3.,4.,0.));
        assert_eq!(projected_warm(n,-old),V::zeros());
        assert_eq!(projected_warm(n,projected),projected);
    }

    #[test]
    fn normal_active_sets_and_soft_squeeze() {
        check([[2.,-1.],[-1.,2.]],[-1.,-1.],[1.,1.]);
        check([[2.,-1.],[-1.,2.]],[-2.,2.],[1.,0.]);
        check([[2.,-1.],[-1.,2.]],[2.,-2.],[0.,1.]);
        check([[2.,-1.],[-1.,2.]],[1.,1.],[0.,0.]);
        let e = 1e-5;
        check([[1.+e,-1.],[-1.,1.+e]],[-e,-e],[1.,1.]);
    }

    #[test]
    fn singular_or_nonfinite_block_is_not_regularized() {
        assert!(lcp([[1.,-1.],[-1.,1.]],[-1.,-1.]).is_none());
        assert!(lcp([[1.,0.],[0.,-1.]],[-1.,-1.]).is_none());
        assert!(lcp([[1.,0.],[0.,1.]],[f64::NAN,-1.]).is_none());
    }

    fn row(normal: V, arm: V, jac: Jacobian, body: &Body, approach: f64, link: usize) -> Row {
        let response = jac; // Identity arm inverse mass for this analytic test.
        let cross = rapier3d::na::Matrix3::new(0.,-arm.z,arm.y, arm.z,0.,-arm.x, -arm.y,arm.x,0.);
        let k = M::identity()*body.inverse_mass-cross*body.inverse_inertia*cross
            +jac*response.transpose();
        Row { approach_speed:approach, angular:Jacobian::zeros(), spin_response:Jacobian::zeros(),
              torque:V::zeros(),gap:0.,slot:(link,1,0,0),arm,normal,jac,response,k,impulse:V::zeros(),mu:1. }
    }

    #[test]
    fn mixed_rows_preserve_exact_affine_body_and_arm_momentum() {
        let mut body = Body { velocity:V::new(0.3,-0.2,0.7),spin:V::new(-0.2,0.1,0.3),
                              inverse_mass:1.,inverse_inertia:M::identity()*0.2 };
        let mut ja = Jacobian::zeros();
        let mut jb = Jacobian::zeros();
        ja[(0,0)]=0.1; ja[(1,1)]=0.2;
        jb[(0,2)]=0.1; jb[(2,3)]=0.15;
        let mut a = row(V::x(),V::new(-2.,0.1,0.),ja,&body,0.1,4);
        let mut b = row(-V::x(),V::new(2.,0.,0.1),jb,&body,0.,5);
        let mut dq = Q::new(2.,0.1,-3.,0.2,0.,0.);
        let (v0,w0,dq0) = (body.velocity,body.spin,dq);
        assert!(pair(&mut a,&mut b,&mut body,&mut dq) > 0.);
        let expected_v = v0+(a.impulse+b.impulse)*body.inverse_mass;
        let expected_w = w0+body.inverse_inertia*(a.arm.cross(&a.impulse)+b.arm.cross(&b.impulse));
        let expected_dq = dq0-a.response.transpose()*a.impulse-b.response.transpose()*b.impulse;
        assert!((body.velocity-expected_v).norm() < 1e-14);
        assert!((body.spin-expected_w).norm() < 1e-14);
        assert!((dq-expected_dq).norm() < 1e-14);
        for r in [&a,&b] {
            let load = r.normal.dot(&r.impulse);
            let slack = r.normal.dot(&(body.speed(r.arm)-r.jac*dq))+r.approach_speed;
            assert!(load >= 0. && slack >= -1e-12 && (load*slack).abs() < 1e-12);
            assert!((r.impulse-r.normal*load).norm() < 1e-14);
        }
        assert!(pair(&mut a,&mut b,&mut body,&mut dq) < 1e-22);
    }
}
