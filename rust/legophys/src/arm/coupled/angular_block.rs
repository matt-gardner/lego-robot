//! Test-only candidate: solve the ORIGINAL angular friction variational
//! inequality at fixed normal load, not a new friction law. Axial interval and
//! rolling disk are exactly the existing 5mm /0.5mm bounds. No normal-cone QP
//! substitution, damping/compliance or altered outer solve tolerance/budget.
use super::*;
use rapier3d::na::{Matrix2,Vector2};

thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn configure(enabled: bool) { ENABLED.with(|v|v.set(enabled)); }
pub(super) fn enabled() -> bool { ENABLED.with(|v|v.get()) }

// The disk multiplier is a monotone secular equation for a strongly monotone
// 2D linear operator. This is a fixed64-bisection mathematical block solve, NOT
//64 extra native dynamics/PGS sweeps or an exposed quality setting.
fn disk(k: Matrix2<f64>, b: Vector2<f64>, radius: f64) -> Option<Vector2<f64>> {
    if radius == 0. { return Some(Vector2::zeros()); }
    let x = k.try_inverse()? * -b;
    if x.norm() <= radius { return Some(x); }
    let (mut lo,mut hi)=(0.,b.norm()/radius);
    if !hi.is_finite() { return None; }
    let identity=Matrix2::identity();
    for _ in 0..64 {
        let middle=lo+(hi-lo)*0.5;
        let trial=(k+identity*middle).try_inverse()? * -b;
        if trial.norm()>radius { lo=middle; } else { hi=middle; }
    }
    Some((k+identity*hi).try_inverse()? * -b)
}

fn original_projection(torque: V, spin: V, normal: V, load: f64, trace: f64) -> V {
    let trial=torque-spin/trace;
    let axial=normal.dot(&trial);
    normal*axial.clamp(-5.*load,5.*load)+(trial-normal*axial).cap_magnitude(0.5*load)
}

fn solve(k: M, free_spin: V, normal: V, load: f64) -> Option<V> {
    if load<0. || !load.is_finite() || !k.iter().chain(free_spin.iter()).all(|v|v.is_finite()) {
        return None;
    }
    if load==0. { return Some(V::zeros()); }
    let symmetric=(k+k.transpose())*0.5;
    symmetric.cholesky()?; // Only check; never replace the original operator.
    let seed=if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() { V::x() }
             else if normal.y.abs() <= normal.z.abs() { V::y() } else { V::z() };
    let tangent=normal.cross(&seed).try_normalize(0.)?;
    let other=normal.cross(&tangent);
    let basis=M::from_columns(&[normal,tangent,other]);
    let operator=basis.transpose()*k*basis;
    let rhs=basis.transpose()*free_spin;
    let axial_bound=5.*load;
    let radius=0.5*load;
    let kt=Matrix2::new(operator[(1,1)],operator[(1,2)],operator[(2,1)],operator[(2,2)]);
    let column=Vector2::new(operator[(1,0)],operator[(2,0)]);
    let row=Vector2::new(operator[(0,1)],operator[(0,2)]);
    let bt=Vector2::new(rhs[1],rhs[2]);
    let accept=|value: V| {
        let world=basis*value;
        let spin=k*world+free_spin;
        let defect=(original_projection(world,spin,normal,load,k.trace())-world).norm();
        // Acceptance uses the existing native update tolerance, not a new
        // material or force tolerance. Otherwise keep the original scalar map.
        (world.iter().all(|v|v.is_finite()) && defect<=1e-6).then_some(world)
    };
    // Free axial direction, rolling interior or active.
    let schur=kt-column*row.transpose()/operator[(0,0)];
    let reduced=bt-column*(rhs[0]/operator[(0,0)]);
    if let Some(t)=disk(schur,reduced,radius) {
        let axial=-(rhs[0]+row.dot(&t))/operator[(0,0)];
        if axial.abs()<=axial_bound {
            if let Some(result)=accept(V::new(axial,t[0],t[1])) { return Some(result); }
        }
    }
    // Axial lower/upper active; each retains the exact rolling disk.
    for sign in [-1.,1.] {
        let axial=sign*axial_bound;
        let t=disk(kt,bt+column*axial,radius)?;
        let axial_speed=operator[(0,0)]*axial+row.dot(&t)+rhs[0];
        if sign*axial_speed<=0. {
            if let Some(result)=accept(V::new(axial,t[0],t[1])) { return Some(result); }
        }
    }
    None
}

pub(super) fn update(row: &Row, body: &Body, dq: Q, load: f64) -> Option<V> {
    let response=body.inverse_inertia+row.angular*row.spin_response.transpose();
    let spin=body.spin-row.angular*dq;
    solve(response,spin-response*row.torque,row.normal,load)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_angular_vi_interior_rolling_twisting_and_both() {
        let k=M::new(2.,0.2,0.1,0.2,3.,0.15,0.1,0.15,4.);
        let normal=V::z();
        for b in [V::new(0.01,0.02,0.03),V::new(10.,-5.,0.01),
                  V::new(0.01,0.02,100.),V::new(10.,-5.,100.),V::new(10.,-5.,-100.)] {
            let torque=solve(k,b,normal,1.).unwrap();
            let spin=k*torque+b;
            assert!((original_projection(torque,spin,normal,1.,k.trace())-torque).norm()<1e-12);
            let axial=normal.dot(&torque);
            assert!(axial.abs()<=5.+1e-14);
            assert!((torque-normal*axial).norm()<=0.5+1e-14);
        }
    }

    #[test]
    fn zero_load_and_invalid_angular_operators_do_not_invent_response() {
        assert_eq!(solve(M::identity(),V::x(),V::z(),0.),Some(V::zeros()));
        assert!(solve(-M::identity(),V::x(),V::z(),1.).is_none());
        assert!(solve(M::zeros(),V::x(),V::z(),1.).is_none());
        assert!(solve(M::identity(),V::x()*f64::NAN,V::z(),1.).is_none());
    }
}
