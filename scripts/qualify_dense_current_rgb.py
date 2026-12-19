"""Representative native qualification of the original trainer's one-image/4-motion/50-target contract."""
import argparse, os, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from so101 import train_entity_sim as te
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.dense_wrist_provider import DenseProvider,verify_sample


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('collection',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=False)
    c=a.collection; cat=read(c/'collection.json');st=read(c/'staging-receipt.json'); assert sha(c/'collection.json')==st['collection_sha256'] and sha(c/'normalization.json')==st['normalization_sha256'] and sha(c/'split.json')==st['split_sha256']
    base=a.data/'hf/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6';robot=a.data/'outputs/dense-pick/scan/robot-6d84c235.json';assert sha(robot)==cat['robot_sha256'];limits=np.array([j['range'] for j in read(robot)['joints']]);assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0';torch.set_num_threads(2);torch.manual_seed(61000);np.random.seed(61000)
    cfg=te.EntityModelConfig(history_steps=4,depth_input=False,current_rgb_only=True);policy=te.SmolVLAPolicy.from_pretrained(str(base));te.attach_entity_modules(policy,cfg);policy=policy.to('mps').eval();policy.model.vlm_with_expert.lm_expert.float();provider=DenseProvider(first_hit_labels=True,graph_reuse=True)
    ds=te.EntityTrajectoryDataset(c,50,4,normalization=read(c/'normalization.json'),excluded_sources=tuple(cat['validation_segments']),wrist_rgb_provider=provider,current_rgb_only=True); assert len(ds)==st['eligible_starts'];qualified={}
    try:
        for rid in ('B-broad-1773-view','C-000-1798-push','C-000-1802-grasp','E-held000-1713-place'):
            opts=[i for i,(e,f) in enumerate(ds.samples) if ds.episodes[e][1]['recording_id']==rid]; i=opts[len(opts)*2//3];t=time.monotonic();ev,s=verify_sample(ds,i,provider,limits);assert len(ev['images'])==1 and s['history_state'].shape==s['history_action'].shape==(4,6);b=default_collate([s]); assert tuple(b['images'].shape)==(1,1,3,240,320)
            with torch.no_grad(): losses,_,_=te.supervised_batch_losses(policy,b,cfg,'mps','blind',False,1.,1.,1.,.1,micro_batch_size=2)
            torch.mps.synchronize();values={k:v.item() for k,v in losses.items()};assert all(np.isfinite(v) for v in values.values());qualified[rid]=dict(**ev,loss_components=values,shape=list(b['images'].shape),motion_shape=list(s['history_state'].shape),wall_s=time.monotonic()-t,photoreal_spp=1024);write(a.out/'partial.json',qualified);print('one_rgb_verified',rid,values['loss'],flush=True)
        write(a.out/'qualification.json',dict(schema='dense-current-rgb-hist4-f50-v2',fresh_entity_model=type(policy.model).__name__,depth_mode='blind',no_optimizer_updates=True,qualified=qualified,collection_sha256=sha(c/'collection.json'),split_sha256=sha(c/'split.json'),normalization_sha256=sha(c/'normalization.json'),eligible_starts=len(ds),actor_boxes='visible wrist mask gold only, not hidden planner geometry'))
    finally:provider.close()
if __name__=='__main__':main()
