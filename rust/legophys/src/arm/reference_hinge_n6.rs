//! PURE before/after arithmetic packets from EXISTING robot fixtures.
//! No World/Robot construction, contacts, integration loop or reference dynamics.
use super::*;
use serde_json::{json,Value};
use std::io::Write;
fn bits(values: impl IntoIterator<Item=f64>) -> Vec<String> {
    values.into_iter().map(|x|{assert!(x.is_finite());format!("{:016x}",x.to_bits())}).collect()
}
#[test]
#[ignore="PURE frozen N6 algebra export, zero engine integration"]
fn reference_hinge_n6_packet() {
    let xml=std::fs::read_to_string(std::env::var("HINGE_ROBOT_XML").unwrap()).unwrap();
    let model=Arm::load(&xml);
    assert_eq!(model.reference_friction_bound(),0.052,"canonical class dry-friction bound");
    model.check_dynamics();
    let raw=std::fs::read_to_string(std::env::var("HINGE_N6_STATES").unwrap()).unwrap();
    let mut inputs=vec![(Q::from([0.2,-0.3,0.4,-0.5,0.6,0.1]),Q::from([0.4,-0.2,0.1,0.3,-0.1,0.2]))];
    for line in raw.lines() {
        let v:Value=serde_json::from_str(line).unwrap();
        if v["case"]==5 && v.get("step").is_some() {
            inputs.push((Q::from_fn(|i,_|v["q"][i].as_f64().unwrap()),Q::from_fn(|i,_|v["dq"][i].as_f64().unwrap())));
        }
    }
    assert_eq!(inputs.len(),52);
    let mut result=Vec::new();
    for (q,dq) in inputs {
        let frames=model.frames(q.into());
        let (mass,bias)=model.dynamics(&frames,dq);
        let inv=mass.try_inverse().unwrap();
        let u=Q::from([0.05,-0.1,0.08,-0.03,0.02,0.01]);
        let motor=Q::from_fn(|i,_| {
            let goal=q[i]+u[i]/model.kp;
            let [lo,hi]=model.limits[i];
            (model.kp*(goal.clamp(lo,hi)-q[i])-model.kv*dq[i]).clamp(-model.torque,model.torque)
        });
        // Exact pre-refactor producing expressions; kept unchanged for comparison.
        let next_dq=dq+inv*(motor-bias)*0.002;
        let next_q=Q::from_fn(|i,_|q[i]+0.002*next_dq[i]+0.);
        let mut shared_dq=dq;
        velocity_kick(&mut shared_dq,inv,motor,bias,0.002);
        assert_eq!(bits(shared_dq.iter().copied()),bits(next_dq.iter().copied()));
        let mut zero_friction_dq=dq;
        let zero=crate::arm::dry_friction::kick(&mut zero_friction_dq,inv,motor,bias,0.002,[0.;6]).unwrap();
        assert_eq!(zero.faces,0);
        assert_eq!(bits(zero_friction_dq.iter().copied()),bits(next_dq.iter().copied()));
        for i in 0..6 { for shift in [0.,-0.,0.001,-0.001] {
            assert_eq!(coordinate_drift(q[i],shared_dq[i],0.002,shift).to_bits(),
                (q[i]+0.002*next_dq[i]+shift).to_bits());
        }}
        result.push(json!({"q":bits(q.iter().copied()),"dq":bits(dq.iter().copied()),
            "mass":bits(mass.iter().copied()),"bias":bits(bias.iter().copied()),
            "inverse_mass":bits(inv.iter().copied()),"motor":bits(motor.iter().copied()),
            "velocity_kick":bits(next_dq.iter().copied()),"coordinate_drift":bits(next_q.iter().copied())}));
    }
    let out=std::env::var("HINGE_N6_OUTPUT").unwrap();
    let mut f=std::fs::OpenOptions::new().create_new(true).write(true).open(out).unwrap();
    serde_json::to_writer(&mut f,&json!({"schema":"N6-pure-hex-packet-v1","fixtures":result,"engine_steps":0})).unwrap();
    f.write_all(b"\n").unwrap();
}
