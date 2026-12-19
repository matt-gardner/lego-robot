"""Fixed real wrist-only held-out tensors, built from original EntityTrajectoryDataset, never saved as pixels."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from so101.control_model.dense_tape import read,write,sha

def require_dense_qualification(collection,qual_path,split):
    report=read(collection/'collection.json');qual=read(qual_path);assert qual.get('depth_mode')=='blind', 'Known-depth diagnostic is not production evidence';assert report['kind']=='dense-wrist-entity-v1' and split and qual['schema']=='live-entity-consumer-v1' and qual['fresh_entity_model']=='EntityVLAFlowMatching' and qual['no_optimizer_updates'] and qual['collection_sha256']==sha(collection/'collection.json') and qual['split_sha256']==sha(collection/'split.json'); train=report['train_segments'];val=report['validation_segments'];assert set(train).isdisjoint(val) and set(report['successful_episodes'])==set(train+val) and set(split['validation'])==set(val) and set(split['training']['all'])==set(train); trainids=set();trainseeds=set();valseeds=set();hashes=[set(),set()]; frozen=report['reserved20_raw_entries'];assert len(frozen)==20
    for path in train+val:
        p=Path(path);e=read(p/'episode.json');held=path in val;assert e['split']==('held' if held else 'train') and sha(p/'frames.jsonl')==e['frames_sha256'];(valseeds if held else trainseeds).add(e['scene_seed']);r=report['recordings'][e['recording_id']];hashes[int(held)].update((r['recording_sha256'],r['pile_sha256'],r['snapshot_sha256']));assert r['recording_sha256']==e['recording_sha256'];
        if not held:
            checks=e['original_grade']['checks']
            if not all(checks.get(k) is True for k in ('bit_exact','system_ok','static_ok','part_part_ok')) or checks.get('positive_windows')!=0:
                # An explicit use decision is distinct from revising the original physics grade.
                decision=read(collection/'training-use.json')
                if not (decision['scope']=='five-qualified-recordings-entity-sft-only' and decision['qualification_sha256']==sha(qual_path)=='55b836de821c794e3ae2d84fa4e82131e364d127784b811d19318d10695f3ae0' and decision['recordings']=={rid:q['recording_sha256'] for rid,q in qual['qualified'].items()} and decision['original_grades_unchanged'] is True and all(checks.get(k) is True for k in ('bit_exact','system_ok','part_part_ok'))):
                    raise ValueError('No matching training-use decision for this exact qualified cohort')
            rid=e['recording_id']; trainids.add(rid);q=qual['qualified'][rid];assert q['recording_sha256']==e['recording_sha256'] and q['action_count']==q['next_observation_labels']==50 and len(q['images'])==4 and q['photoreal_spp']==1024 and all(np.isfinite(v) for v in q['loss_components'].values()) and q['action_units']=='degrees and gripper percent';assert e['original_grade']['behavior_success'] and e['original_grade']['sample_reader_passed'];receipt=read(p.parent/'admission.json');assert receipt['training_admission'] is True and receipt['qualification_sha256']==sha(qual_path) and receipt['recording_sha256']==q['recording_sha256']
    assert trainids==set(qual['qualified']) and not trainseeds&(valseeds|{x['seed'] for x in frozen}) and not hashes[0]&hashes[1] and not hashes[0]&{v for x in frozen for v in (x['recording_sha256'],x.get('prefix_sha256'),x['pile_sha256'])};return report

class DenseValidationPanel:
    def __init__(self,dataset,provider,output,seed,collection):
        import os
        self.collection=Path(collection);self.endpoint=os.environ.get('SO101_SIGNED_PANEL_RAM_SOCKET') if getattr(provider,'signed_geometry',False) else None;self.ram_receipt=None
        self.ds=dataset;self.provider=provider;self.out=output;self.seed=seed;self.cache=[];self.pending=read(collection/'collection.json')['unavailable_validation_only']; self.history=read(output/'validation_history.json') if (output/'validation_history.json').exists() else []; self.members=[];self.set_id=None;self.begin=time.monotonic();self.previous=None
    def evaluate(self,policy,config,device,mode,coeffs,step,first_step,samples_seen=None):
        from so101.train_entity_sim import isolated_evaluation,supervised_batch_losses
        torch.mps.synchronize();start=time.monotonic();prev=step-first_step if self.previous is None else step-self.previous;train_s=start-self.begin;cold=self.set_id is None
        attach=False
        with isolated_evaluation(policy,device),torch.no_grad():
            if cold and self.endpoint:
                from .panel_identity import identity
                from .panel_ram import exchange,unpack
                panel=read(self.out/'validation_set.json');key,_=identity(self.ds,self.collection,self.seed,mode,panel);blob,receipt=exchange(self.endpoint,key)
                if blob is None:raise RuntimeError('Expected prepared signed RAM panel; refusing silent per-process rebuild')
                self.cache,nbytes=unpack(blob,panel['members']);del blob;self.members=panel['members'];self.set_id=panel['id'];self.ram_receipt={**receipt,'tensor_bytes':nbytes,'consumer_pid':__import__('os').getpid()};attach=True;cold=False
            if cold:
                by={}
                for ix,(ei,f) in enumerate(self.ds.samples):
                    _,e,rows=self.ds.episodes[ei]; by.setdefault(e['recording_id'],[]).append((ix,e,rows,f))
                for ident in sorted(by):
                    choices=by[ident]; ix,e,rows,f=choices[len(choices)//2]; seed=int(hashlib.sha256((str(self.seed)+ident).encode()).hexdigest()[:8],16);np.random.seed(seed)
                    try: b=default_collate([self.ds[ix]])
                    except ValueError as ex:
                        if not str(ex).startswith('texture mapping not supported:'):raise
                        self.pending[ident]=str(ex);continue
                    self.members.append({'id':ident,'recording':e['recording_sha256'],'source_frame':rows[f]['source_frame'],'history_frames':[x['source_frame'] for x in self.provider.images],'tick':rows[f]['tick'],'seed':seed,'original_grade':e['original_grade']});self.cache.append((b,seed));print('validation_member',ident,flush=True)
                self.provider.close();assert self.members;protocol={'version':('simulated-signed-command-all-actions-v3' if getattr(self.provider,'signed_geometry',False) else 'original-entity-wrist-one-hist4-f50-v2' if self.ds.current_rgb_only else 'original-entity-wrist-four-f50-v1'),'members':self.members,'normalization':self.ds.normalization(),'depth_mode':mode};self.set_id=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();write(self.out/'validation_set.json',{'id':self.set_id,**protocol,'unavailable':self.pending})
            torch.mps.synchronize();t=time.monotonic();components=[]
            for b,seed in self.cache:
                torch.manual_seed(seed);torch.mps.manual_seed(seed);losses,_,_=supervised_batch_losses(policy,b,config,device,mode,False,1.,*coeffs,micro_batch_size=2);v={k:float(x) for k,x in losses.items()};assert all(np.isfinite(x) for x in v.values());components.append(v)
            torch.mps.synchronize()
        elapsed=time.monotonic()-start;averages={k:float(np.mean([x[k] for x in components])) for k in components[0]};result={'step':step,'samples_seen':samples_seen,'mean_loss':averages['loss'],'components':averages,'set_id':self.set_id,'n_trajectories':len(self.members),'n_poses':len(self.cache),'validation_wall_s':elapsed,'train_wall_s':train_s,'n_train_steps':prev,'overhead_fraction':elapsed/(elapsed+train_s),'materialization_wall_s':t-start,'kind':'warm_cross_process_attach' if attach else 'cold_materialization' if cold else 'warm_ram_reuse','job_ram':self.ram_receipt,'rollout_behavior_measured':False};self.history.append(result);write(self.out/'validation_history.json',self.history);self.begin=time.monotonic();self.previous=step;return result
