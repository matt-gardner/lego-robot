"""Read-only qualification of candidate training rows through the original entity forward/loss (no Adam, no updates)."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from so101 import train_entity_sim as te
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.dense_wrist_provider import DenseProvider,verify_sample

p=argparse.ArgumentParser();p.add_argument('collection',type=Path);p.add_argument('out',type=Path);p.add_argument('base',type=Path);p.add_argument('robot',type=Path);a=p.parse_args();started=time.monotonic();assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available();torch.manual_seed(61000);np.random.seed(61000);torch.set_num_threads(2); catalog=read(a.collection/'collection.json'); assert sha(a.robot)==catalog['robot_sha256'];limits=np.array([j['range'] for j in read(a.robot)['joints']]); cfg=te.EntityModelConfig(history_steps=4,depth_input=True);model=te.SmolVLAPolicy.from_pretrained(str(a.base));te.attach_entity_modules(model,cfg);model=model.to('mps').eval();model.model.vlm_with_expert.lm_expert.float(); assert type(model.model).__name__=='EntityVLAFlowMatching'; provider=DenseProvider(); ds=te.EntityTrajectoryDataset(a.collection,50,4,4,excluded_sources=tuple(catalog['validation_segments']),wrist_rgb_provider=provider); done={}; ids=sorted({ep['recording_id'] for s,ep,rows in ds.episodes},key=lambda k:(k!='E-held000-1713-place',k)); print('candidate rows',ids,flush=True)
for rid in ids:
    options=[(abs(ds.episodes[e][2][f]['source_frame']-68),i) for i,(e,f) in enumerate(ds.samples) if ds.episodes[e][1]['recording_id']==rid]; _,i=min(options); t=time.monotonic(); ev,sample=verify_sample(ds,i,provider,limits);batch=default_collate([sample]);
    with torch.no_grad(): loss,_,_=te.supervised_batch_losses(model,batch,cfg,'mps','known',False,1.,1.,1.,.1,micro_batch_size=2)
    torch.mps.synchronize();components={k:v.item() for k,v in loss.items()};assert all(np.isfinite(v) for v in components.values());done[rid]={**ev,'loss_components':components,'wall_s':time.monotonic()-t,'photoreal_spp':1024};write(a.out/'qualification.partial.json',{'qualified':done});print('verified_real_entity_batch',rid,components,flush=True)
provider.close();assert len(done)==7 and done['E-held000-1713-place']['visible_future_entity_slots']>0;write(a.out/'qualification.json',{'schema':'live-entity-consumer-v1','collection_sha256':sha(a.collection/'collection.json'),'split_sha256':sha(a.collection/'split.json'),'qualified':done,'eligible_starts':len(ds),'fresh_entity_model':type(model.model).__name__,'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'normalization':ds.normalization(),'no_optimizer_updates':True,'wall_s':time.monotonic()-started});print('qualified',len(done),flush=True)
