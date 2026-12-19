import json
import numpy as np
import pytest
import torch
from so101.control_model.dense_tape import KIND,sha,starts,write
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.dense_planner import PlannerCommands


def test_known_hidden_and_partial_keep_same_geometry_unknown_excluded(tmp_path):
    p=tmp_path/'ep';p.mkdir();digest='a'*64;rows=[]
    for i in range(63):
        rows.append(dict(source_frame=i,tick=i,prior_valid=i>0,state=[i]*6,action=[i]*6,previous_applied=[i-1]*6,phase='view',command_roles=['object'],command_visibility=[float(i%2)],visible_mask_command_boxes=[[0]*5],command_boxes=[[.9,.8,.2,0,0]],command_depth_m=[.77],command_depth_valid=[1],command_center_valid=[1]))
    (p/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));write(p/'episode.json',dict(task='view',eligible_starts=len(starts(rows,4,50)),recording_sha256=digest,frames_sha256=sha(p/'frames.jsonl')))
    entries=[]
    for i,v in [(4,True),(5,True),(6,False),(7,None)]:
        entries.append(dict(recording_sha256=digest,tick=i,source_frame=i,latest_observation_tick=i,entities=[dict(role='object',entity_id='named',geometry_known=v is not None,visible=v,full_box_cxcywhr=[.3,.4,.2,.1,0] if v is not None else None,evidence_sha256='b'*64)]))
    art=tmp_path/'planner-wrist.json'; doc=dict(schema='causal-wrist-commands-v1',entries=entries);write(art,doc);write(tmp_path/'collection.json',dict(kind=KIND,successful_episodes=[str(p)],planner_annotations_sha256=sha(art)))
    class RGB:
        def prepare(self,*args):pass
        def __call__(self,src,r):return np.zeros((240,320,3),np.uint8)
    ds=EntityTrajectoryDataset(tmp_path,50,4,wrist_rgb_provider=RGB(),current_rgb_only=True);assert [i for _,i in ds.samples]==[4,5,6];samples=[ds[i] for i in range(3)]
    for s in samples:
        torch.testing.assert_close(s['entity_box'][0],torch.tensor([.3,.4,.15,.05,0.]));assert s['roles'][0]=='object' and not s['entity_depth_valid'].any() and not s['entity_camera_position'].any()
    assert [s['entity_visibility'][0].item() for s in samples]==[1.,1.,0.]
    entries[0]['latest_observation_tick']=8;write(art,doc)
    with pytest.raises(ValueError,match='noncausal'):PlannerCommands(art,sha(art))
