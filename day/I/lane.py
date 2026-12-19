"""Check/export original trajectories without overwriting existing stage receipts. No trainer."""
from collect import *
from post import verify,export
from named_motion import audit as motion_audit

def read(f):return json.loads(f.read_text()) if f.is_file() else {}
def original(m):
 c=m['command'];r=m.get('result',{});return bool(r.get('pass') if c in ('view','push') else r.get('grasp_pass') if c=='grasp' else r.get('picked') and r.get('placed'))
def causal(d):
 f=d/'causal_history.npz';p=d/'pre_action_joints.npz';v=d/'terminal_measured_state.npz'
 if f.is_file() or not (p.is_file() and v.is_file()):return
 with np.load(p) as z,np.load(v) as last:
  ticks=z['obs_completed_ticks'];q=np.r_[z['q_rad'],last['q_rad'][None]];vel=np.r_[z['qdot_rad_s'],last['qdot_rad_s'][None]];actual=z['servo_setpoint_after_ff_rad'];prior=np.zeros((len(ticks),actual.shape[1]));ok=ticks>0;prior[ok]=actual[ticks[ok]-1];dst=d/'causal_history.tmp.npz';np.savez_compressed(dst,completed_ticks=ticks,measured_q_rad=q[ticks],measured_qdot_rad_s=vel[ticks],prior_applied_mask=ok,prior_applied_servo_rad=prior,prior_applied_tick=ticks-1);dst.replace(f)
def report(rows):
 keys='attempts recordings original_behavior_success behavior_success replay_energy_checked bit_exact original_physics_clear review_only input_exported grounded grounded_behavior_success input_ready'.split();counts={c:dict.fromkeys(keys,0)|dict(distinct_seeds=[],behavior_success_seeds=[]) for c in ('view','grasp','place','push')};out=[];controlled=[]
 for d,m in rows:
  c=counts[m['command']];ch=read(d/'check.json');im=read(d/'images.json');bs=bool(ch.get('behavior_success'));rgb=bool(im.get('actual_images'));ground=(d/'public_command.json').is_file() and rgb;phys=bool(ch.get('bit_exact') and ch.get('replay_energy_checked') and not ch.get('reasons'));reasons=ch.get('reasons',[]).copy();st=m['status'];g=bool(ch.get('replay_energy_checked'));en=ch.get('energy_category');
  secondary=False
  if m['command']=='grasp' and not bs and ch.get('bit_exact') and original(m):
   proof=read(d/'native_hold_support.json');motion=read(d/'episode.motion.json').get('from_hold_onset_through_last_observation',{});geom=read(d/'terminal_hold_geometry_v2.json');source=m['recording_sha256'];secondary=bool(proof.get('source_sha256')==source and proof.get('target_index')==m['target'] and proof.get('passes') and proof.get('exact_replay') and motion.get('jaw_frame_max_mm',100)<=2 and geom.get('minimum_height_gain_all_hold_observations_mm',0)>0)
   if secondary:
    bs=True
    if not (d/'secondary_behavior.json').exists():save(d/'secondary_behavior.json',dict(behavior_success=True,command='grasp',source_sha256=source,previous_conservative_aabb_pass=geom.get('passes'),basis='bit-exact native per-tick only named jaw contact, zero nonjaw impulse, jaw support balances weight, measured positive elevation and continuous jaw stability',evidence='native_hold_support.json',original_gates_and_files_unchanged=True))
  if m['command']=='place' and ch.get('bit_exact') and (d/'target_release_support_ledger.json').is_file():
   from support_suffix import measure
   suffix=measure(d);tests=read(d/'release_withdraw_rest.json');keys_required=('prefix_exact','frozen_goal','face_declared','held_through_carry','at_release','cleared','rest_without_arm','rest_settled');signed=bool(suffix['source_sha256']==m['recording_sha256'] and suffix['duration_s']>=.5 and suffix['ticks_with_upward_static_impulse']==suffix['post_withdrawal_rest_ticks'] and .98<=suffix['mean_static_fraction_of_weight']<=1.02 and suffix['max_abs_nonstatic_force_N']<=.001 and abs(m['result']['final_z_above_rest_mm'])<=1)
   ordinary_extra=True
   if m.get('ordinary_orientation_rule_id'):
    from level_contract import ORDINARY_RULE,recorded_endpoint
    cf=d/'ordinary_place_command.json';decl=read(cf);assert m['ordinary_orientation_rule_id']==decl['orientation_rule_id']==ORDINARY_RULE and sha(cf)==m['ordinary_place_command_sha256'] and decl['xy_goal_m']==m['declared_goal_xy_m']
    with np.load(d/'episode.npz',allow_pickle=False) as rec:obs=recorded_endpoint(decl,rec)
    ordinary_extra=bool(obs['observed_xy_error_mm']<=decl['xy_tolerance_mm'] and obs['observed_face_error_deg']<=decl['face_level_tolerance_deg']);rf=d/'ordinary_replay_endpoint.json'
    if not rf.exists():save(rf,dict(rule_id=ORDINARY_RULE,command_sha256=sha(cf),recording_sha256=m['recording_sha256'],**obs,endpoint_pass=ordinary_extra))
   strict_signed=signed
   if m.get('release_controller')=='place.near-surface-controlled-opening.v1':
    from surface_grade import supported_at_rest
    assert decl['release_controller']==m['release_controller'];ledger=read(d/'target_release_support_ledger.json');assert ledger['bit_exact_reference_sha256']==m['recording_sha256']
    ev=supported_at_rest(ledger,suffix['first_completed_tick'],suffix['last_completed_tick']);executed=all(tests.get(k) for k in ('cleared','rest_without_arm','rest_settled')) and m['result'].get('release_check',{}).get('outcome') not in (None,'not_opened','stuck_on_finger')
    signed=bool(ev['present'] and suffix['duration_s']>=decl['rest_min_s']);resolved=bool(original(m) and executed and signed and ordinary_extra)
    if not (d/'surface_task_outcome.json').exists():save(d/'surface_task_outcome.json',dict(controller=m['release_controller'],recording_sha256=m['recording_sha256'],generator_outcome=original(m),task_outcome=resolved,executed_withdrawn_settled=bool(executed),table_support_evidence=ev,strict_signed_diagnostic=strict_signed,exact_replay=bool(ch['bit_exact']),original_energy_reasons=ch.get('reasons'),grounding_separate=True,trainer_admission=False))
   else:resolved=bool(original(m) and all(tests.get(k) for k in keys_required) and signed and ordinary_extra)
   secondary=resolved and not bs;bs=resolved
   if not (d/'signed_rest_behavior.json').exists():save(d/'signed_rest_behavior.json',dict(behavior_success=resolved,signed_static_support=signed,source_sha256=m['recording_sha256'],static_fraction_of_weight=suffix['mean_static_fraction_of_weight'],maximum_nonstatic_vertical_force_N=suffix['max_abs_nonstatic_force_N'],terminal_ticks=[suffix['first_completed_tick'],suffix['last_completed_tick']],original_generator_pass=original(m),original_endpoint_overlap=tests.get('table_support'),required_non_support_conditions={k:tests.get(k) for k in keys_required},support_evidence='terminal_rest_support.json',original_receipts_unchanged=True,grounding_and_energy_separate=True))
  if g and not bs:reasons.append('command_not_confirmed')
  if im and not ground:reasons.append('public_command_unavailable')
  if st not in ('generating','planning_held','recorded'):reasons.append(st)
  if ch.get('error'):reasons.append('check_error')
  if ch.get('bit_exact'):causal(d)
  row=dict(id=d.name,manifest=str((d/'manifest.json').relative_to(root)),seed=m['seed'],command=m['command'],target=m['target'],part=m['part'],split=m['split'],split_group=m['split_group'],canonical_pile_group=f"list26:seed_{m['seed']:05d}",status=st,original_behavior_success=original(m),behavior_success=bs,secondary_native_support_confirmation=secondary,replay_energy_checked=g,bit_exact=bool(ch.get('bit_exact')),original_physics_clear=phys,review_only=bool(reasons),reasons=reasons,energy_category=en,grounded=ground,input_exported=rgb,grounded_behavior_success=ground and bs,causal_history=(d/'causal_history.npz').exists(),input_ready=False,trainer_load_tested=False)
  if d.name.startswith('Icontrolled-'):
   from level_contract import adjudicate
   controlled.append(dict(id=d.name,status=st,rule_id=m.get('controlled_rule_id'),manifest=row['manifest'],legacy_original_grade=original(m) if st=='recorded' else None,separate_grade=adjudicate(d),grounded=ground,energy_reasons=ch.get('reasons')));continue
  out.append(row);c['attempts']+=1;c['recordings']+=st=='recorded';c['distinct_seeds'].append(m['seed']);
  if bs:c['behavior_success_seeds'].append(m['seed'])
  for k in keys[2:]:c[k]+=int(row[k])
 for c in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):c[k]=sorted(set(c[k]))
 save(root/'progress.json',dict(updated=now(),cutoff=None if continuous else '2026-12-19T00:00:00Z',counts=counts,attempt_manifests=out,controlled_experiments=controlled,disk_free_GiB=round(shutil.disk_usage(root).free/2**30,1),trainer_admission='not tested; original_physics_clear and behavior_success are separate; no admission inferred'))
def main(kind):
 assert kind in ('images','check','progress');lock=(root/(kind+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  rows=[(f.parent,read(f)) for f in sorted(root.glob('I*/manifest.json'))];active=any(m['status'] in ('generating','planning_held') for d,m in rows);jobs=[(d,m) for d,m in rows if m['status']=='recorded' and not (d/f'{kind}.json').exists()] if kind!='progress' else [];finish=time.time()>cut+40 and not active
  if kind=='progress':
   report(rows)
   if not continuous:
    from validation_stream import refresh
    refresh()
   if finish and all((d/'images.json').exists() and (d/'check.json').exists() for d,m in rows if m['status']=='recorded'):return
  elif jobs:
   d,m=min(jobs,key=lambda p:(not original(p[1]),p[0].name));print(now(),kind,d.name,flush=True)
   try:
    if shutil.disk_usage(root).free<20e9:raise RuntimeError('disk guard')
    if kind=='check':motion_audit(d);ret=verify(m,d)
    else:ret=export(m,d)
   except Exception:ret={'error':traceback.format_exc()};print(ret,flush=True)
   save(d/f'{kind}.json',ret|{'finished':now()});continue
  elif finish:return
  time.sleep(8)
if __name__=='__main__':main(sys.argv[1])
