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

/// Remove one row's excess closing speed with an equal and opposite normal
/// impulse on the arm and the body (the row's full response k), so the
/// correction is momentum-conserving and only dissipates. Returns the load.
pub(super) fn stabilize(row: &Row, body: &mut Body, dq: &mut Q, closing: f64) -> Option<f64> {
    let kn = row.normal.dot(&(row.k * row.normal));
    if !(kn > 1e-14) || !(closing > 0.) {
        return None;
    }
    let load = closing / kn;
    *dq -= row.response.transpose() * (row.normal * load);
    body.apply(row.arm, row.normal * load);
    Some(load)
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

/// Two-row (jaw 4 / jaw 5 on one body) momentum-conserving stabilization:
/// the exact 2x2 Signorini block on the closing speeds with the full arm+body
/// response including the cross term, so a squeezed light body is not shuttled
/// between the jaws by scalar row-by-row corrections. Rows' impulses are not
/// changed (this is a velocity projection, not a solver iterate).
pub(super) fn stabilize_pair(a: &Row, b: &Row, body: &mut Body, dq: &mut Q) -> Option<[f64; 2]> {
    let k = [[a.normal.dot(&(a.k*a.normal)), cross(a,b,body)],
             [cross(b,a,body), b.normal.dot(&(b.k*b.normal))]];
    let rhs = [a.normal.dot(&(body.speed(a.arm)-a.jac * *dq))+a.approach_speed,
               b.normal.dot(&(body.speed(b.arm)-b.jac * *dq))+b.approach_speed];
    if rhs[0] >= 0. && rhs[1] >= 0. {
        return None;
    }
    let next = lcp(k, rhs)?;
    for (row, load) in [(a,next[0]),(b,next[1])] {
        let impulse = row.normal*load;
        body.apply(row.arm, impulse);
        *dq -= row.response.transpose()*impulse;
    }
    Some(next)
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
    fn stabilization_pair_is_exact_block_and_conserves_momentum() {
        let mut body = Body { velocity:V::new(0.3,-0.2,0.1),spin:V::new(-0.2,0.1,0.3),
                              inverse_mass:50.,inverse_inertia:M::identity()*0.2 };
        let mut ja = Jacobian::zeros();
        let mut jb = Jacobian::zeros();
        ja[(0,0)]=0.1; ja[(1,1)]=0.2;
        jb[(0,5)]=-0.1; jb[(2,3)]=0.15;
        let a = row(V::x(),V::new(-2.,0.1,0.),ja,&body,0.,4);
        let b = row(-V::x(),V::new(2.,0.,0.1),jb,&body,0.,5);
        let mut dq = Q::new(9.,0.1,-3.,0.2,0.,40.);
        let (v0,w0,dq0) = (body.velocity,body.spin,dq);
        let l = stabilize_pair(&a,&b,&mut body,&mut dq).unwrap();
        let (ia,ib) = (a.normal*l[0],b.normal*l[1]);
        assert!((body.velocity-(v0+(ia+ib)*body.inverse_mass)).norm() < 1e-12);
        assert!((body.spin-(w0+body.inverse_inertia*(a.arm.cross(&ia)+b.arm.cross(&ib)))).norm() < 1e-12);
        assert!((dq-(dq0-a.response.transpose()*ia-b.response.transpose()*ib)).norm() < 1e-12);
        for (r,load) in [(&a,l[0]),(&b,l[1])] {
            let slack = r.normal.dot(&(body.speed(r.arm)-r.jac*dq))+r.approach_speed;
            assert!(load >= 0. && slack >= -1e-10 && (load*slack).abs() < 1e-9);
        }
        // Already separating: nothing applied.
        assert!(stabilize_pair(&a,&b,&mut body,&mut dq).is_none_or(|l| l[0].abs()+l[1].abs() < 1e-9));
    }

    #[test]
    fn coupled_stabilization_removes_closing_and_conserves_momentum() {
        let mut body = Body { velocity:V::new(0.3,-0.2,0.7),spin:V::new(-0.2,0.1,0.3),
                              inverse_mass:1.,inverse_inertia:M::identity()*0.2 };
        let mut ja = Jacobian::zeros();
        ja[(0,0)]=0.1; ja[(1,1)]=0.2; ja[(0,5)]=0.3;
        let r = row(V::x(),V::new(-2.,0.1,0.),ja,&body,0.,4);
        let mut dq = Q::new(9.,0.1,-3.,0.2,0.,1.);
        let closing = r.normal.dot(&(r.jac*dq-body.speed(r.arm)))-r.approach_speed;
        assert!(closing > 0.);
        let (v0,w0,dq0) = (body.velocity,body.spin,dq);
        let load = stabilize(&r,&mut body,&mut dq,closing).unwrap();
        assert!(load > 0.);
        // The SAME impulse on both sides (no arm-only correction).
        let j = r.normal*load;
        assert!((body.velocity-(v0+j*body.inverse_mass)).norm() < 1e-14);
        assert!((body.spin-(w0+body.inverse_inertia*r.arm.cross(&j))).norm() < 1e-14);
        assert!((dq-(dq0-r.response.transpose()*j)).norm() < 1e-14);
        // Closing speed removed exactly; an immovable-body projection would leave the body unchanged.
        let after = r.normal.dot(&(r.jac*dq-body.speed(r.arm)))-r.approach_speed;
        assert!(after.abs() < 1e-12);
        // Degenerate response: no invented impulse.
        let z = row(V::x(),V::zeros(),Jacobian::zeros(),&Body{velocity:V::zeros(),spin:V::zeros(),inverse_mass:0.,inverse_inertia:M::zeros()},0.,4);
        let mut b2 = Body { velocity:V::zeros(),spin:V::zeros(),inverse_mass:0.,inverse_inertia:M::zeros() };
        let mut d2 = dq;
        assert!(stabilize(&z,&mut b2,&mut d2,1.).is_none());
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
