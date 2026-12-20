"""Exercise the actual discover -> convert -> publish transaction, not fake catalog rows."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from refresh_resident_catalog import BASE, refresh,read,sha


def put(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))


def setup(d):
    p=d/BASE/'collection';put(p/'collection.json',dict(train_segments=[],validation_segments=[],successful_episodes=[],recordings={},simulated_amodal_segments={},reserved20_manifest_sha256='0'*64));put(p/'normalization.json',{});put(d/BASE/'sources.json',[]);put(d/'validation-next20-20261218/manifest.json',dict(entries=[],excluded_from_training_seeds=[]));put(d/'dense-pick/scan/robot-6d84c235.json',dict(joints=[{'range':[-3,3]}]*6));put(d/'entity-recording-inventory-20261219-b/legacy-ledgers.json',{'rows':[]})


def packet(d,id_,seed):
    root=d/'day-20261218/J';p=root/id_;p.mkdir(parents=True);n=125;t=np.arange(n+1);q=np.ones((n+1,6))*t[:,None]*.003;q[:,0]+=seed/1000;cmd=q[:-1];bodies=np.zeros((n+1,1,7));bodies[:,:,3]=1
    np.savez(p/'episode.npz',q=q,t=.002*t,cmd=cmd,tick_phase=np.array(['move']*n),bodies=bodies,links=bodies,texts=json.dumps([json.dumps({'part_id':'brick'})]),target=0);h=sha(p/'episode.npz');np.savez(p/'native_causal.npz',obs_to_tick=t,joint_q_rad=q,previous_control_index=t-1,previous_applied_joint_setpoints_rad=np.vstack([q[:1]*0,cmd]),has_previous_applied=t>0);put(p/'frozen_command_source.json',dict(command='grasp',source_tick=0,target_index=0,target_part='brick'));put(p/'manifest.json',dict(command='grasp',seed=seed,recording_sha256=h,pile_sha256='a'*64,original_behavior_pass=True));put(p/'behavior.json',dict(behavior_success=True));return h


def test_first_j_source_arrives_after_prior_publication(tmp_path):
    d=tmp_path/'raw';dest=tmp_path/'store';dest.mkdir();setup(d);a=refresh(d,dest,dest,d);assert read(a/'summary.json')['records']==0
    h=packet(d,'j-fresh',30);b=refresh(d,dest,dest,d);orig=read(b/'collection.json');assert orig['recordings']['j-fresh']['recording_sha256']==h;old_seg=orig['train_segments'][0];assert (Path(old_seg)/'episode.json').is_file();assert (Path(read(Path(old_seg)/'episode.json')['dense_recording'])/'episode.npz').samefile(d/'day-20261218/J/j-fresh/episode.npz');assert read(a/'collection.json')['train_segments']==[]
    assert refresh(d,dest,dest,d)==b # idempotent; no duplicate offsets or tape
    packet(d,'j-incoming',31);c=refresh(d,dest,dest,d);cat=read(c/'collection.json');assert set(cat['recordings'])=={'j-fresh','j-incoming'};assert cat['recordings']['j-fresh']==orig['recordings']['j-fresh'];assert len(cat['train_segments'])==2
    (d/'day-20261218/J/j-fresh/episode.npz').unlink()
    with pytest.raises(ValueError,match='supersede published'):refresh(d,dest,dest,d)
    assert read(dest/'CURRENT.json')['revision']==c.name
