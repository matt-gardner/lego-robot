"""Package native 500 Hz setpoints + latest available photographic observations for LeRobot SFT.

Each continuous span becomes one episode, but all spans retain the same pile family.
Proof mode emits a bounded real prefix; it never labels that prefix as a complete demonstration.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('render_root',type=Path);p.add_argument('output',type=Path);p.add_argument('--proof-ticks',type=int); a=p.parse_args(); r=a.render_root; images=r/'photo'; prep=json.loads((r/'timing.json').read_text()); raw=a.episode/'episode.npz'; assert hashlib.sha256(raw.read_bytes()).hexdigest()==prep['source_sha256']; native=np.load(a.episode/'public/native_causal.npz'); q=native['joint_q_rad'];qdot=native['joint_qdot_rad_s']; prev=native['previous_applied_joint_setpoints_rad'];prior_valid=native['has_previous_applied'];idx=native['obs_to_tick']; action=np.load(raw,allow_pickle=False)['cmd']; assert len(q)==len(action)+1 and np.array_equal(native['previous_control_index'],np.arange(len(q))-1)
    source=images/'source.png'; public=json.loads((images/'command.json').read_text()); geom=json.loads((images/'grounding.json').read_text()); assert geom['visible_target_pixels']>0 and geom['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest(); binary=public['phrase'] in ('place','push'); assert not binary or geom['goal_center_visible']; entities={e['role']:e['box_cxcywhr'] for e in public['entities']}; assert 'object' in entities and (not binary or 'destination' in entities); boxes=np.r_[entities['object'],entities.get('destination',[0]*5)].astype('float32'); context=np.r_[boxes,1.,float(binary)].astype('float32'); manifest=json.loads((a.episode/'manifest.json').read_text()); state_names=[f'{kind}_{j}' for kind in ('q','qdot','prev_applied') for j in range(6)]+['previous_valid']+[f'{e}_{c}' for e in ('target','destination') for c in ('cx','cy','w','h','angle')]+['target_valid','destination_valid']; features={'observation.state':{'dtype':'float32','shape':(31,),'names':state_names},'action':{'dtype':'float32','shape':(6,),'names':[f'joint_{i}_target_rad' for i in range(6)]},'observation.images.wrist':{'dtype':'image','shape':(240,320,3),'names':['height','width','channel']},'observation.images.command_source':{'dtype':'image','shape':(300,400,3),'names':['height','width','channel']}}
    repo='local/lego-overnight-photo'; source_rgb=np.asarray(Image.open(source).convert('RGB')).copy();
    @lru_cache(maxsize=3)
    def wrist(i):return np.asarray(Image.open(images/f'wrist_{i:04d}.png').convert('RGB')).copy()
    def state(t):return np.r_[q[t],qdot[t],prev[t] if prior_valid[t] else np.zeros(6),float(prior_valid[t]),context].astype('float32')
    segs=prep['segments'];
    if a.proof_ticks:
        assert 50<=a.proof_ticks<=idx[segs[0][1]]-idx[segs[0][0]]; spans=[(int(idx[segs[0][0]]),int(idx[segs[0][0]])+a.proof_ticks)]
    else:
        assert (images/'complete.json').exists();spans=[(int(idx[l]),int(idx[h])) for l,h in segs]
    ds=LeRobotDataset.create(repo_id=repo,root=a.output,fps=500,robot_type='so101',features=features,use_videos=False,image_writer_threads=2);starts=[]; written=0
    for l,h in spans:
        starts.append(written)
        for t in range(l,h):
            ob=int(np.searchsorted(idx,t,side='right')-1); assert idx[ob]<=t;ds.add_frame({'observation.state':state(t),'action':action[t].astype('float32'),'observation.images.wrist':wrist(ob),'observation.images.command_source':source_rgb,'task':public['phrase']});written+=1
        ds.save_episode()
    ds.finalize();del ds
    cfg=TrainPipelineConfig(dataset=DatasetConfig(repo_id=repo,root=str(a.output),eval_split=0.),policy=SmolVLAConfig(device='cpu'),num_workers=0,tolerance_s=.0001); train,held=make_train_eval_datasets(cfg);assert held is None and len(train)==written;H=cfg.policy.chunk_size; checks=[]
    for (l,h),start in zip(spans,starts):
        for off in sorted({0,min(17,h-l-1),h-l-1}):
            s=train[start+off]; act=s['action'].reshape(H,6);real=min(H,h-l-off);np.testing.assert_allclose(act[:real].numpy(),action[l+off:l+off+real].astype('float32'),rtol=0,atol=0); np.testing.assert_array_equal(s['action_is_pad'].numpy(),np.arange(H)>=real);np.testing.assert_allclose(s['observation.state'].reshape(-1,31)[-1].numpy(),state(l+off),rtol=0,atol=0);assert s['observation.images.wrist'].shape[-3:]==(3,240,320);checks.append([start+off,l+off,real]);
    batch=next(iter(torch.utils.data.DataLoader(train,batch_size=2,num_workers=0)));assert batch['action'].shape==(2,H,6);out={'dataset_factory':'lerobot.datasets.factory.make_train_eval_datasets','policy_config':'SmolVLAConfig','native_hz':500,'action_horizon':H,'rows':written,'segments_original_ticks':spans,'boundary_samples_checked':checks,'source_sha256':prep['source_sha256'],'seed_group':manifest.get('split_group') or f"list26:seed_{manifest['seed']:05d}",'scope':'loader_proof_prefix_only' if a.proof_ticks else 'complete_derived_training_example','batch_shape':list(batch['action'].shape),'physical_diagnostics_unchanged':True,'optimizer_steps':0}; (a.output/'ingestion.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out),flush=True)
if __name__=='__main__':main()
