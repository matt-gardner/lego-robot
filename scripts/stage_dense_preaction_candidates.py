"""CPU staging of additional confirmed packets; only source target identity is bound, not source-view pixels/boxes."""
import argparse
from pathlib import Path
import traceback
import numpy as np
from overnight_pause_index import make_index
from so101.control_model.dense_tape import read,write,sha,convert


def stage(r,root,limits):
    raw=Path(r['packet']);m=read(raw/'manifest.json');recording=raw/'episode.npz'
    assert r['hash_verified'] and sha(recording)==r['recording_sha256']==m['recording_sha256']
    assert not r['holdout_excluded'] and r['original_success'] is True and r['behavior_confirmed_any']
    g=read(raw/'source_grounding_original.json')
    if not (g.get('original') is True and g.get('retrospective') is False and g.get('grounded') is True and g.get('source_completed_ticks')==0):
        raise ValueError('no grounded, original tick-zero source identity receipt')
    p=raw/'public_command.json';public=read(p)
    if not (sha(p)==g['public_packet_sha256'] and public['phrase']==m['command']==r['command'] and public['command_id']==r['id'] and public['source_timestamp']==0):
        raise ValueError('source command hash/id/phrase/time mismatch')
    if m['command'] not in ('view','grasp'):raise ValueError('destination binding not implemented')
    target=int(m['env']['TARGET']);assert target==int(m['target']);part=m['part']
    row=root/'derived'/r['id'];(row/'public').mkdir(parents=True,exist_ok=False)
    (row/'episode.npz').symlink_to(recording)
    write(row/'frozen_command_source.json',dict(command=m['command'],source_tick=0,target_index=target,target_part=part,goal_xy=None,
                                                evidence='original tick-zero command+generation env; recorded target/part checked by convert; no external image or box'))
    with np.load(raw/'pre_action_joints.npz') as pre,np.load(raw/'terminal_measured_state.npz') as terminal:
        q=np.concatenate([pre['q_rad'],terminal['q_rad'].reshape(1,6)]);ap=pre['servo_setpoint_after_ff_rad'];n=len(ap)
        assert int(terminal['completed_tick'])==n and q.shape==(n+1,6) and ap.shape==(n,6) and np.isfinite(q).all() and np.isfinite(ap).all()
        np.testing.assert_allclose(pre['pre_time_s'],.002*np.arange(n),atol=1e-8,rtol=0)
        np.testing.assert_allclose(terminal['time_s'],.002*n,rtol=0,atol=1e-8)
        prior=np.zeros_like(q);prior[1:]=ap;ix=pre['obs_completed_ticks'];prev=np.arange(n+1)-1
        np.savez_compressed(row/'public/native_causal.npz',obs_to_tick=ix,joint_q_rad=q,previous_control_index=prev,has_previous_applied=prev>=0,previous_applied_joint_setpoints_rad=prior)
    _,plan=make_index(recording);paths=convert(row,raw,r,root/'candidate_tapes',r['family'],'train',limits,r,plan,target_source='aligned_controls')
    count=sum(read(Path(d)/'episode.json')['eligible_starts'] for d in paths);assert count==r['measured_starts']
    files=['manifest.json','source_grounding_original.json','public_command.json','aligned_controls.npz','pre_action_joints.npz','terminal_measured_state.npz']
    return dict(id=r['id'],command=m['command'],seed=m['seed'],source_hashes={k:sha(raw/k) for k in files},source_provenance=r,
                frozen_binding_sha256=sha(row/'frozen_command_source.json'),causal_sha256=sha(row/'public/native_causal.npz'),eligible_starts=count,
                segments=paths,wrist_planner_annotation='not demonstrated by these source files',status='staged_only_not_admitted')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('robot',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176';limits=np.array([j['range'] for j in read(a.robot)['joints']]);rows=[];ex=[]
    for r in read(a.inventory):
        if not (r.get('conversion_bucket')=='needs_frozen_command_binding' and r['behavior_confirmed_any'] and r['command'] in ('view','grasp') and r.get('causal_source')=='combine_verified_preaction_terminal'):continue
        try:rows.append(stage(r,a.out,limits))
        except Exception as e:ex.append(dict(id=r['id'],exception=repr(e),traceback=traceback.format_exc()))
    write(a.out/'candidate-index.json',dict(kind='candidate-tapes-not-training-use-v2',inventory_sha256=sha(a.inventory),rows=rows,exceptions=ex))
    print(len(rows),'staged;',sum(x['eligible_starts'] for x in rows),'candidate starts;',len(ex),'exceptions')

if __name__=='__main__':main()
