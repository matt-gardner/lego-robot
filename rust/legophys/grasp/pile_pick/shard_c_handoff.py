"""Private shard handoff, NOT a review publication or training split/admission decision."""
import collections,datetime,json,subprocess,sys
from shard_c_collect import OUT,HERE,save
p=json.loads((OUT/'progress.json').read_text()); counts=collections.Counter(); byseed=collections.defaultdict(list); rows=[]
for rel in p['attempt_manifests']:
 f=OUT/rel; row=f.parent; m=json.loads(f.read_text()); cmd=m['command']; post=m.get('post',{}); v=post.get('checks'); e={}; paths={}
 for key,name in {'trajectory':'episode.npz','actor_observations':'inputs.npz','native_measured_state':'episode.proprio.npz','previous_applied_control_source':'episode.applied.npz','private_action_and_mask_labels':'supervision.npz','public_command':'public_command.json','public_source_image':'public_source.png','replay_and_energy':'episode.verify.json','motion':'episode.motion.json','original_lift_and_force_diagnostics':'jaw_contact_audit.json','direct_settle_support':'initial_support_audit.json','wrist_movie':'wrist.mp4','visual_hash_receipt':'inputs.receipt.json','place_goal_audit':'frozen_goal_check.json'}.items():
  if (row/name).exists():paths[key]=str((row/name).relative_to(OUT))
 if 'replay_and_energy' in paths:
  vr=json.loads((OUT/paths['replay_and_energy']).read_text());w=vr['energy_whole']; e=dict(bit_exact=vr['bit_exact_all'],system_ok=w['system_ok'],static_ok=w['static_ok'],part_part_ok=w['part_part_ok'],flagged_bins_gt1uJ=len(vr['flagged_100ms_gt_1uJ']),max_bin_uJ=vr['max_window']['excess_uJ']); counts['checked']+=1
 if m['status']=='generating':cls='generation_pending'
 elif m.get('failure_reason')=='deferred_to_grasp_first_lane':cls='administrative_deferral_no_actions'
 elif not m.get('recording'):cls='no_trajectory'
 elif not m.get('original_behavior_pass'):cls='original_negative'
 elif post.get('input_ready'):cls='fully_checked_pending_production_trainer'
 elif post.get('review_only'):cls='review_only'
 else:cls='qualification_pending'
 counts[cls]+=1
 if m.get('recording'):counts['recordings']+=1
 if 'visual_hash_receipt' in paths:counts['image_exports']+=1
 byseed[m['split_group']].append(m['id']);rows.append(dict(id=m['id'],manifest=rel,seed=m['seed'],command=cmd,target=m['target_part'],split=m['split'],split_group=m['split_group'],status=cls,original_success=m.get('original_behavior_pass'),behavior_success=post.get('behavior_success'),trajectory_sha256=m.get('recording_sha256'),artifact_paths=paths,energy_checks=e,reasons=post.get('reasons',([m['failure_reason']] if 'failure_reason' in m else []))))
held=[]
for mpath in sorted(OUT.glob('C-held-*/manifest.json')):
 m=json.loads(mpath.read_text());d=mpath.parent;sf=d/'suffix_result.json';s=json.loads(sf.read_text()) if sf.exists() else {};held.append(dict(id=m['id'],seed=m['seed'],prefix=m.get('secure_grasp_prefix'),prefix_sha256=m.get('prefix_sha256'),status=m['status'],goal_found=bool(m.get('goals_found')),release=s.get('release_check',{}).get('outcome'),xy_error_mm=s.get('final_xy_error_mm'),vertical_rest_error_mm=s.get('final_z_above_rest_mm'),final_speed_m_s=s.get('final_speed_m_s'),tilt_change_deg=s.get('final_tilt_deg'),unchanged_place_pass=s.get('placed'),wall_generation_s=s.get('wall_s'),wall_suffix_s=s.get('suffix_wall_s')))
save(OUT/'grasp_first_summary.json',dict(secure_grasps_tried=len(held),goals_found=sum(r['goal_found'] for r in held),clear_releases=sum(r['release']=='clear' for r in held),with_measured_final_state=sum(r['xy_error_mm'] is not None for r in held),within_frozen_xy_10mm=sum(r['xy_error_mm'] is not None and r['xy_error_mm']<=10 for r in held),unchanged_place_pass=sum(r['unchanged_place_pass'] is True for r in held),attempts=held))
assert set(byseed)=={r['split_group'] for r in rows} and len(rows)==len({r['id'] for r in rows});save(OUT/'handoff_manifest.json',dict(schema='private-shard-c-morning-handoff-v1',snapshot_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete='--final' in sys.argv,cutoff_utc='2026-12-18T15:00:00Z',description='Audit/loader handoff, not production admission. Original successes and failures are preserved. No trainer run; end-to-end loader acceptance remains untested. Energy flags are review-only. Split groups attach all commands/retries for each source seed; do not randomly split individual rows.',runtime='runtime_identity.json',terminal_semantics='proprio_layout.json',source_branch='helper/overnight/shard-c',source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),counts=dict(counts),world_groups=byseed,rows=rows));print(dict(counts))
