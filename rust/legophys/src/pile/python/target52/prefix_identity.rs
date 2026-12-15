//! ONE new1280prefix, then immutable within-build serialization/inventory only.
use super::*;
use arm::coupled::Robot;
use serde::Serialize;
use serde_json::{json,Value};
use std::io::Write;
use std::path::Path;
fn bytes(path:&Path,v:&[u8]){
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();f.write_all(v).unwrap();
}
fn json_file(path:&Path,v:&Value){
    let file=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
    let mut f=std::io::BufWriter::new(file);serde_json::to_writer(&mut f,v).unwrap();f.write_all(b"\n").unwrap();f.flush().unwrap();
}
fn graph<T:Serialize+?Sized>(v:&T)->Value{lossless_fields::capture(v).unwrap()}
pub(super) fn settlement_report(w:&World)->Value{
    let r=w.settlement.report();let bodies:Vec<_>=r.bodies.iter().map(|b|json!({
        "spec_kind":b.spec.kind,"spec_id":graph(&b.spec.id),"spec_name":b.spec.name,
        "spec_radius_m":graph(&b.spec.radius_m),"finite":b.finite,
        "translation_path_m":graph(&b.translation_path_m),"rotation_path_rad":graph(&b.rotation_path_rad),
        "motion_bound_m":graph(&b.motion_bound_m),"path_bound_m":graph(&b.path_bound_m),
        "translation_envelope_m":graph(&b.translation_envelope_m),"rotation_envelope_rad":graph(&b.rotation_envelope_rad),
        "envelope_bound_m":graph(&b.envelope_bound_m)})).collect();
    json!({"settled":r.settled,"status":r.status,"criterion":format!("{:?}",r.criterion),
        "path_status":r.path_status,"envelope_status":r.envelope_status,
        "worst_path_index":graph(&r.worst_path_index),"worst_envelope_index":graph(&r.worst_envelope_index),
        "complete":r.complete,"finite":r.finite,"epoch":graph(&r.epoch),"invalidation":r.invalidation,
        "start_tick":graph(&r.start_tick),"end_tick":graph(&r.end_tick),"observed_ticks":graph(&r.observed_ticks),
        "config":graph(&r.config),"bodies":bodies,"worst_index":graph(&r.worst_index)})
}
fn save(w:&World,label:&str,out:&Path)->(Vec<u8>,Value){
    let before=bincode::serialize(w).unwrap();bytes(&out.join(format!("{label}-before.bin")),&before);
    // Entire ACTUAL Serialize projection: private model/cache/shape fields included.
    let inventory=graph(w);json_file(&out.join(format!("{label}-fields.json")),&inventory);drop(inventory);
    let observed=json!({"settlement":{
            "config":graph(&w.settlement.config),"enabled":w.settlement.enabled(),
            "epoch":w.settlement.epoch(),"readonly_report":settlement_report(w),
            "opaque_skipped_fields":["specs","previous","history","internal_tick"]},
        "impulse_observer":{"enabled":w.impulse_observer.enabled,"instance_id":w.impulse_observer.instance_id,
            "epoch":w.impulse_observer.epoch,"last":graph(&w.impulse_observer.last),
            "current_capture_active":crate::impulse_ledger::active()},
        "test_flags":Robot::reliability_snapshot_inspection(),"finite_stats":Robot::reliability_finite_stats(),
        "old_active_stats":Robot::reliability_active_stats()});
    json_file(&out.join(format!("{label}-observational.json")),&observed);
    let public=json!({"tick":w.tick,"robot_step":w.robot_step,"dt_bits":format!("{:016x}",w.dt.to_bits()),
        "target_pick_state":graph(&w.pick_state()),"poses":graph(&w.poses()),"velocities":graph(&w.velocities()),
        "arm_poses":graph(&w.arm_poses()),"arm_velocities":graph(&w.arm_velocities()),
        "arm_contacts":graph(&w.arm_contacts()),"arm_depth":graph(&w.arm_depth()),"parts_len":w.parts.len(),
        "all_observed_state_finite":w.poses().iter().flatten().chain(w.velocities().iter().flatten()).all(|x|x.is_finite())
            &&w.robot.as_ref().unwrap().reliability_all_finite(),
        "prefix_target_pose_f64":w.poses()[51],"prefix_slip_f64":w.pick_state().unwrap().1});
    json_file(&out.join(format!("{label}-public.json")),&public);
    let after=bincode::serialize(w).unwrap();bytes(&out.join(format!("{label}-after.bin")),&after);
    let record=json!({"label":label,"before_bytes":before.len(),"after_bytes":after.len(),
        "inspection_mutation_guard_byte_equal":before==after,"parts_len":w.parts.len(),
        "snapshot_serializer":"unchanged native bincode","inventory_is_human_readable":false,
        "scope":"all serialized native physics values plus separate observational getters",
        "uninspected_opaque_state":["private HashMap allocation/capacity/hasher state not exposed by native Serialize",
            "serde-skipped observational settlement evidence internals","process-local topology/allocator caches not World snapshot inputs"],
        "part_narrow_geometry_skipped_present":!w.parts.is_empty(),"world_steps_after_prefix":0,
        "finite_factory_or_root_or_map_or_lu_calls_after_prefix":0});
    json_file(&out.join(format!("{label}-metadata.json")),&record);(before,record)
}
#[test]
#[ignore="FrozenONE1280prefix within-build snapshot identity ONLY; no suffix/finite candidate"]
fn original52_prefix_identity_once(){
    let folder=std::env::var("LEGOPHYS_PREFIX_IDENTITY_OUTPUT").unwrap();let out=Path::new(&folder);
    std::fs::create_dir(out).expect("new immutable prefix-only diagnostic capture directory");
    json_file(&out.join("invocation.json"),&json!({"schema":"original52-prefix-identity-invocation-v1",
        "plan":"ORIGINAL52_PREFIX_IDENTITY_PLAN.md@d0ce989","base":"77e4d52648fbeea04c8d81deb1212576308f0b66",
        "implementation":std::env::var("LEGOPHYS_PREFIX_IDENTITY_SOURCE").unwrap(),
        "test_binary_sha256":std::env::var("LEGOPHYS_PREFIX_IDENTITY_BINARY_SHA256").unwrap(),
        "planned_world_ticks":1280,"planned_prefix_count":1,"suffixes":0,"external_snapshot_input":false}));
    Robot::reliability_finite_configure(false);Robot::reliability_active_configure(false);
    Robot::reliability_angular(false);Robot::reliability_warm(false);Robot::reliability_block(false);
    Robot::reliability_context(None,"");AUDIT.with(|v|v.set(None));
    let (mut original,initial_error)=initial_world();original.step(1280); // THE ONLY World.step invocation.
    let mut records=Vec::new();let (o,record)=save(&original,"O",out);records.push(record);
    let a:World=bincode::deserialize(&o).unwrap();let (a1,record)=save(&a,"A1",out);records.push(record);
    let b:World=bincode::deserialize(&o).unwrap();let (b1,record)=save(&b,"B1",out);records.push(record);
    let a2world:World=bincode::deserialize(&a1).unwrap();let (a2,record)=save(&a2world,"A2",out);records.push(record);
    let b2world:World=bincode::deserialize(&b1).unwrap();let (b2,record)=save(&b2world,"B2",out);records.push(record);
    let guard=records.iter().all(|v|v["inspection_mutation_guard_byte_equal"]==true);
    let result=json!({"schema":"original52-prefix-identity-capture-v1","records":records,
        "actual_world_ticks":1280,"actual_prefix_count":1,"actual_deserializations":4,"suffix_ticks":0,
        "max_initial_arm_error":initial_error,"all_inspection_mutation_guards":guard,
        "raw_O_A1_equal":o==a1,"raw_O_B1_equal":o==b1,"raw_A1_B1_equal":a1==b1,
        "raw_A1_A2_equal":a1==a2,"raw_B1_B2_equal":b1==b2,
        "same_new_build_only":true,"old_fivepath_gate_waived":false,"world_snapshot_cross_native_allowed":false,
        "raw_mismatch_is_a_diagnostic_result_not_test_failure":true,"runtime_adopted":false});
    json_file(&out.join("capture-summary.json"),&result);println!("ORIGINAL52_PREFIX_IDENTITY {result}");
    assert!(guard,"readonly inspection altered native snapshot bytes; retain all captures");
}
