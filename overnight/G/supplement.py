"""Index s1936's corrected endpoint evidence separately. No new episode, seed, or admission."""
from collect import *
def summary():
 d=root/'G00009-s1936-held-place';read=lambda name:json.loads((d/name).read_text());m=read('manifest.json');check=read('check.json');strict=read('behavior.json');ss=read('terminal_rest_support.json');motion=read('terminal_rest_interval.json');g=read('release_withdraw_rest.json');r=m['result'];assert ss['source_sha256']==m['recording_sha256'] and check['bit_exact'] and check['review_only'] and not strict['behavior_success'] and r['placed'] and all(g[k] for k in ('prefix_exact','frozen_goal','face_declared','held_through_carry','at_release','cleared','rest_without_arm'));assert motion['terminal_path_mm']==motion['terminal_rotation_path_deg']==0 and ss['ticks_with_upward_static_impulse']==ss['post_withdrawal_rest_ticks']==500 and abs(ss['min_static_fraction_of_weight']-1)<1e-12 and abs(ss['mean_static_fraction_of_weight']-1)<1e-12 and ss['max_abs_nonstatic_force_N']==0
 rec=dict(episode_id=d.name,seed=m['seed'],split_group=m['split_group'],recording_sha256=m['recording_sha256'],command='place',status='supplemental_verified_behavior',strict_behavior_success=False,strict_headline_increment=0,additional_episodes=0,additional_independent_seeds=0,review_only=True,energy_flags=check['reasons'],proofs={n:sha(d/n) for n in ('behavior.json','check.json','episode.verify.json','release_withdraw_rest.json','terminal_rest_interval.json','terminal_rest_support.json','prefix_replay.json','landing_boundaries.json')},annotation='Same recorded s1936 PLACE. Original strict receipt unchanged. Correct endpoint characterization and signed weight support, not a physics waiver or a new training example. Grounding and trainer proof separate.');p=d/'supplemental_behavior.json'
 if p.exists():assert read(p.name)==rec
 else:save(p,rec)
 return dict(verified_behavior_count=1,counts_by_command=dict(place=1),ids=[d.name],receipts=[str(p.relative_to(root))],strict_headline_increment=0,additional_episodes=0,additional_independent_seeds=0)
if __name__=='__main__':
 index=summary();p=root/'supplemental_behavior_index.json'
 if p.exists():assert index==json.loads(p.read_text())
 else:save(p,index)
 print(index)
