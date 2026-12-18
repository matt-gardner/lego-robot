"""Bounded supervised pilot, recorded poses only; launch via sync_gpu_dashboard.py --local."""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from transformers import AutoTokenizer
from overnight_pause_index import make_index
from so101.dense_live_training import DenseLiveTrainingDataset
from so101.live_dense_photo import RecordedPhotoRenderer

clock = time.perf_counter


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def no_images(event, args):
    if event == 'open' and isinstance(args[0], str) and args[0].lower().endswith(('.png','.jpg','.jpeg','.webp','.mp4','.parquet')):
        raise RuntimeError('Stored raster input forbidden: ' + args[0])


def exclusive():
    procs = subprocess.check_output(['ps','-axo','comm='], text=True).splitlines()
    if any(Path(p.strip()).name.lower() in {'draw-things-cli','llama-server','mlx_lm.generate'} for p in procs):
        raise RuntimeError('Another native GPU compute executable is present; refusing overlap')


class TimedRenderer(RecordedPhotoRenderer):
    def __init__(self, *args, **kwargs):
        self.stats = Counter()
        super().__init__(*args, **kwargs)
        assert self._profile['samples'] == 1024 and mi.variant() == 'metal_ad_rgb'

    def _frame(self, i):
        t = clock(); super()._frame(i); dr.sync_thread()
        self.stats['geometry_s'] += clock()-t

    def _render(self, sensor, seed):
        # Same integrator, sampling rate, exposure and conversion as the parent renderer.
        kind = 'wrist' if isinstance(sensor,int) else 'source'
        t = clock(); pix = mi.render(self._sc, sensor=sensor, spp=1024, seed=seed)
        dr.eval(pix); dr.sync_thread(); self.stats[kind+'_trace_s'] += clock()-t
        t = clock(); img = np.array(mi.Bitmap(pix*self._profile['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True), copy=True)
        self.stats[kind+'_readback_s'] += clock()-t
        return img


def choose(ds, phases, names, count):
    kept = {t:i for i,t in enumerate(ds.source_ticks)}
    out = []
    for i in range(count):
        phase = names[i%len(names)]; pool = [int(t) for t in ds.idx[:-1] if t in kept and phases[t]==phase and ds.ends[kept[t]]-t >= ds.horizon]
        if not pool: raise ValueError(f'No eligible full-horizon recorded observations in {phase}')
        index = min(len(pool)-1, int(len(pool)*((i//len(names)+1)/(2+(count-1-i%len(names))//len(names)))))
        out.append((phase,kept[pool[index]]))
    assert len(set(out))==len(out)
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('data',type=Path); ap.add_argument('out',type=Path); ap.add_argument('--train',default='E-held000-1713-place'); ap.add_argument('--validation',default='E-held000-1720-place'); ap.add_argument('--steps',type=int,default=10); args=ap.parse_args()
    assert 8<=args.steps<=16 and not (args.out/'summary.json').exists()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='0' and torch.backends.mps.is_available()
    sys.addaudithook(no_images); exclusive(); torch.set_num_threads(2); torch.manual_seed(73)
    root=args.data/'outputs/overnight-20261218/E'; rows=[root/args.train,root/args.validation]; meta=[json.loads((r/'manifest.json').read_text()) for r in rows]
    for k in ('split_group','seed','pile_sha256','snapshot_sha256','pile'): assert meta[0][k]!=meta[1][k]
    cohort={}; sets=[]; picks=[]; cold={}; args.out.mkdir(exist_ok=True,parents=True)
    for split,row,m in zip(('train','val'),rows,meta,strict=True):
        exclusive(); t=clock(); _,plan=make_index(row/'episode.npz'); receipt=json.loads((row/'sample_reader.receipt.json').read_text()); assert receipt['source_sha256']==plan['source_sha256']
        check=json.loads((row/'episode.verify.json').read_text()); assert m['original_behavior_pass'] and check['bit_exact_all'] and check['command_outcome']['placed'] and check['sha256']==m['recording_sha256']==plan['source_sha256']; save(args.out/(split+'_physics.json'),{k:check[k] for k in ('sha256','bit_exact_all','command_outcome','physical_contact_check','flagged_100ms_gt_1uJ','command_window_excess_uJ','max_neighbor_speed_m_s')})
        plan_path=args.out/(split+'_timing.json'); save(plan_path,plan)
        t1=clock(); renderer=TimedRenderer.open(row,variant='metal_ad_rgb'); dr.sync_thread(); t2=clock(); ds=DenseLiveTrainingDataset(row,plan_path,renderer)
        # Require the coordinator's explicit corrected canonical encoding, never the old raw five-coordinate concatenation.
        assert len(ds.context)==12 and not np.allclose(ds.context[:5],renderer.command['entities'][0]['box_cxcywhr'])
        with np.load(row/'episode.npz',allow_pickle=False) as data: phases=data['tick_phase']
        names=['approach','descend','close','lift','transport','place','release','retract'] if split=='train' else ['approach','place']
        selected=choose(ds,phases,names,args.steps if split=='train' else 2); picks.append(selected); sets.append(ds)
        cold[split]={'plan_s':t1-t,'scene_and_grounding_s':t2-t1,'consumer_s':clock()-t2}; cohort[split]={**{k:m[k] for k in ('split_group','seed','pile_sha256','snapshot_sha256','pile')},'row':row.name,'recording':plan['source_sha256'],'grounding':renderer.grounding,'command':renderer.command,'policy_context':ds.context.tolist(),'selected':[(p,ds.source_ticks[i]) for p,i in selected]}; save(args.out/'cohort.json',cohort)
    ds=sets[0]; ix=ds.source_ticks
    x=np.concatenate((ds.q[ix],ds.dq[ix],np.where(np.asarray(ds.valid[ix]).reshape(-1,1),ds.prior[ix],0)),axis=1); y=ds.actions[ix]
    stats={k:{'mean':arr.mean(0,dtype=np.float64).astype('float32').tolist(),'std':np.maximum(arr.std(0,dtype=np.float64),1e-4).astype('float32').tolist()} for k,arr in [('state18',x),('action6',y)]}; save(args.out/'normalization.json',{'train_only':meta[0]['split_group'],'n':len(x),**stats})
    t=clock(); hub=args.data/'hf/hub'; weights=next((hub/'models--lerobot--smolvla_base/snapshots').glob('*/model.safetensors')).parent; vlm=next((hub/'models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots').glob('*/tokenizer.json')).parent
    cfg=SmolVLAConfig.from_pretrained(str(weights)); cfg.device='mps'; cfg.vlm_model_name=str(vlm); cfg.load_vlm_weights=False; cfg.empty_cameras=0
    cfg.input_features={'observation.state':PolicyFeature(FeatureType.STATE,(31,)),'observation.images.camera1':PolicyFeature(FeatureType.VISUAL,(3,240,320)),'observation.images.camera2':PolicyFeature(FeatureType.VISUAL,(3,300,400))}
    cfg.save_pretrained(args.out/'policy_config'); save(args.out/'cold.json',cold)
    model=SmolVLAPolicy.from_pretrained(str(weights),config=cfg,local_files_only=True).to('mps'); tok=AutoTokenizer.from_pretrained(str(vlm),local_files_only=True)
    pars=[p for p in model.parameters() if p.requires_grad]; assert all(p.device.type=='mps' for p in model.parameters()); anchor=model.model.action_out_proj.weight; assert anchor.requires_grad
    opt=torch.optim.AdamW(pars,lr=1e-5,betas=tuple(cfg.optimizer_betas),eps=cfg.optimizer_eps,weight_decay=cfg.optimizer_weight_decay); torch.mps.synchronize(); cold['model_load_s']=clock()-t
    save(args.out/'cold.json',cold); steps=[]; source_hash={}; valid_picks=picks[1]
    image_prepare={}; prepare=model.prepare_images
    def timed_prepare(batch):
        torch.mps.synchronize(); t=clock(); imgs,masks=prepare(batch); torch.mps.synchronize()
        assert len(imgs)==2 and all(im.device.type=='mps' for im in imgs)
        image_prepare['s']=clock()-t; return imgs,masks
    model.prepare_images=timed_prepare
    def step(mode,item,seed):
        exclusive(); train=mode=='train'; ds=sets[0 if train else 1]; model.train(train); phase,index=item; torch.manual_seed(seed); opt.zero_grad(set_to_none=True); torch.mps.synchronize(); wall=clock(); ds.renderer.stats.clear(); batch=torch.utils.data.default_collate([ds[index]]); rec=ds.audit[-1]; timing=dict(ds.renderer.stats)
        assert rec['tick']==int(ds.idx[rec['source_frame']]) and not batch['action_is_pad'].any(); np.testing.assert_array_equal(batch['action'][0].numpy(),ds.actions[rec['tick']:rec['tick']+ds.horizon]); assert source_hash.setdefault(id(ds),rec['source_sha256'])==rec['source_sha256']
        for k,statskey,d in [('observation.state','state18',18),('action','action6',6)]:
            v=batch[k][...,:d]; v.sub_(torch.tensor(stats[statskey]['mean'])).div_(torch.tensor(stats[statskey]['std']))
        tokens=tok([s+'\n' for s in batch.pop('task')],return_tensors='pt',padding=True); batch[OBS_LANGUAGE_TOKENS]=tokens.input_ids; batch[OBS_LANGUAGE_ATTENTION_MASK]=tokens.attention_mask.bool(); timing['batch_preprocess_s']=clock()-wall-sum(timing.values()); t=clock(); batch={k:v.to('mps') for k,v in batch.items()}; torch.mps.synchronize(); timing['transfer_s']=clock()-t
        t=clock();
        for cam,label in [('camera1','wrist_sha256'),('camera2','source_sha256')]:
            image=batch['observation.images.'+cam][0].cpu().permute(1,2,0).numpy(); assert hashlib.sha256(np.rint(image*255).astype('uint8').tobytes()).hexdigest()==rec[label]
        before=anchor.detach().clone() if train else None; torch.mps.synchronize(); timing['audit_s']=clock()-t; t=clock()
        # Supply explicit flow-matching noise/time: avoid MPS's unsupported beta sampler. Draws match the configured training distributions; validation paired exactly.
        rng=np.random.default_rng(seed); noise=torch.tensor(rng.standard_normal((1,cfg.chunk_size,cfg.max_action_dim),dtype=np.float32),device='mps'); flow_t=torch.tensor([rng.beta(1.5,1.0)*.999+.001],device='mps',dtype=torch.float32)
        with torch.set_grad_enabled(train): loss,_=model(batch,noise=noise,time=flow_t)
        torch.mps.synchronize(); timing['mps_image_prepare_s']=image_prepare.pop('s'); timing['forward_s']=clock()-t-timing['mps_image_prepare_s']; lossvalue=loss.item(); assert np.isfinite(lossvalue); changes={}
        if train:
            t=clock(); loss.backward(); torch.mps.synchronize(); timing['backward_s']=clock()-t; t=clock(); grad=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True).item(); assert grad>0; opt.step(); torch.mps.synchronize(); timing['clip_optimizer_s']=clock()-t; change=(anchor.detach()-before).abs().max().item(); assert np.isfinite(change) and change>0; changes={'gradient_l2_preclip':grad,'action_head_max_delta':change}
        elapsed=clock()-wall; row=dict(mode=mode,phase=phase,loss=lossvalue,seed=seed,wall_s=elapsed,samples_per_s=1/elapsed,mps_driver_bytes=torch.mps.driver_allocated_memory(),mps_tensor_bytes=torch.mps.current_allocated_memory(),rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**rec,**changes,stages=timing); steps.append(row); save(args.out/'live_input_training.json',{'cold':cold,'steps':steps}); print(json.dumps(row),flush=True); return lossvalue
    def checkpoint(name,n):
        out=args.out/(name+'.pt'); tmp=out.with_suffix('.partial'); torch.save({'trainable':{k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad},'base':str(weights),'vlm':str(vlm),'cfg':str(cfg),'step':n,'normalization':stats,'cohort':cohort},tmp); tmp.replace(out)
    for i,item in enumerate(valid_picks): step('validation_before',item,1000+i)
    for i,item in enumerate(picks[0]):
        step('train',item,2000+i)
        if i==0: checkpoint('first_update',1)
    checkpoint('final_update',args.steps)
    for i,item in enumerate(valid_picks): step('validation_after',item,1000+i)
    ck=args.out/'final_update.pt'; digest=hashlib.file_digest(ck.open('rb'),'sha256').hexdigest(); chk=torch.load(ck,map_location='cpu',weights_only=True); torch.testing.assert_close(chk['trainable']['model.action_out_proj.weight'],anchor.detach().cpu(),rtol=0,atol=0)
    named={k:v for k,v in model.named_parameters() if v.requires_grad}; assert set(chk['trainable'])==set(named)
    for key,p in named.items(): assert torch.equal(chk['trainable'][key],p.detach().cpu()), key
    warm=[s for s in steps if s['mode']=='train'][1:]; warm_report={'n':len(warm),'throughput_samples_per_s':len(warm)/sum(s['wall_s'] for s in warm),'median_wall_s':float(np.median([s['wall_s'] for s in warm])),'median_stage_s':{k:float(np.median([s['stages'].get(k,0) for s in warm])) for k in sorted(set().union(*(s['stages'] for s in warm)))},'peak_mps_driver_bytes':max(s['mps_driver_bytes'] for s in steps),'peak_rss_bytes':max(s['rss_peak_bytes'] for s in steps)}
    save(args.out/'summary.json',{'warm_train_excluding_first':warm_report,'updates':args.steps,'batch_size':1,'trainable_parameters':sum(p.numel() for p in pars),'checkpoint':str(ck),'checkpoint_sha256':digest,'frozen_base':str(weights),'heldout_paired_losses':[[steps[i]['loss'],steps[-len(valid_picks)+i]['loss']] for i in range(len(valid_picks))],'rollout_behavior_measured':False,'cold':cold,'steps':steps}); print('Completed supervised-only pilot, no rollout evaluation',flush=True)


if __name__=='__main__': main()
