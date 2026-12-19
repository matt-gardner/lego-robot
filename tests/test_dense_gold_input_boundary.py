"""Distinct from real consumer qualification: deterministic learned-input boundary regression."""
import json
import numpy as np
import torch
from so101.control_model.dense_tape import KIND,sha,starts,write
from so101.control_model.simulation_dataset import EntityTrajectoryDataset

class FakeWrist:
    def prepare(self,*args):pass
    def __call__(self,src,r):return np.full((240,320,3),r['source_frame'],np.uint8)

def test_private_tracking_targets_cannot_change_blind_actor_inputs(tmp_path):
    p=tmp_path/'segment';p.mkdir(); rows=[]
    for i in range(60):
        rows.append(dict(source_frame=i,tick=i*17,prior_valid=i>0,state=[i]*6,action=[i+1]*6,previous_applied=[i-1]*6,phase='view',command_roles=['object'],command_visibility=[1],visible_mask_command_boxes=[[.4,.6,.1,.01,.02]],command_boxes=[[.12,.88,.1,.01,.02]],command_depth_m=[.28],command_depth_valid=[1],command_center_valid=[1]))
    (p/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));write(p/'episode.json',{'task':'view','eligible_starts':len(starts(rows,4,50)),'frames_sha256':sha(p/'frames.jsonl')});write(tmp_path/'collection.json',{'kind':KIND,'successful_episodes':[str(p)]});ds=EntityTrajectoryDataset(tmp_path,50,4,4,wrist_rgb_provider=FakeWrist());before=ds[0];
    calls=[]
    class CurrentWrist(FakeWrist):
        def __call__(self,src,r):calls.append(r['source_frame']);return super().__call__(src,r)
    one=EntityTrajectoryDataset(tmp_path,50,4,4,wrist_rgb_provider=CurrentWrist(),current_rgb_only=True)[0]
    assert calls==[4] and tuple(one['images'].shape)==(1,3,240,320)
    torch.testing.assert_close(one['images'][0],before['images'][-1]);assert one['history_state'].shape==one['history_action'].shape==(4,6)
    for key in ('history_state','history_action','actions','future_box'):torch.testing.assert_close(one[key],before[key])
    for r in ds.episodes[0][2]:r['command_boxes']=[[.99,.01,.09,.04,-.03]];r['command_depth_m']=[.91]
    after=ds[0];
    for key in ('images','entity_box','entity_visibility','entity_camera_position','entity_depth_m','entity_depth_valid','entity_mask','history_state','history_action','actions'):
        torch.testing.assert_close(before[key],after[key],rtol=0,atol=0)
    assert not after['entity_camera_position'].any() and not after['entity_depth_valid'].any() and not after['entity_depth_m'].any();assert not torch.equal(before['future_box'],after['future_box']) and not torch.equal(before['future_depth_m'],after['future_depth_m']);assert before['roles']==after['roles'] and before['task']==after['task'];torch.testing.assert_close(after['entity_box'][0],torch.tensor([.4,.6,.1,.01,.02]))
