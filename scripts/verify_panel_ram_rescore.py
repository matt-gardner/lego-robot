"""Independent consumer of the persistent panel; evaluate two known checkpoints, never start an optimizer or publish to training history."""
import argparse,os,time
from pathlib import Path
import psutil
from so101.control_model.dense_tape import read,write,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('owner',type=Path);a=p.parse_args();out=a.owner/'independent-rescore.json';assert not out.exists();deadline=time.monotonic()+1800
    while not (a.owner/'owner.json').exists():
        if not psutil.pid_exists(read(a.owner/'job.json')['pid']) or time.monotonic()>deadline:raise RuntimeError('No verified RAM owner')
        time.sleep(2)
    import torch,numpy as np
    from own_fixed_validation_ram import held_dataset
    from so101.control_model.panel_identity import identity
    from so101.control_model.panel_ram import exchange,unpack
    from so101.train_entity_sim import EntityModelConfig,SmolVLAPolicy,attach_entity_modules,isolated_evaluation,supervised_batch_losses
    c=a.source/'collection';panel=read(a.source/'validation_set.json');job=read(a.owner/'job.json');log=read(a.source/'training/sft_training.json');cfg=log['run_config'];ds,provider=held_dataset(c);start=time.monotonic();key,_=identity(ds,c,cfg['validation_seed']+100000,'blind',panel);assert key==job['key'];blob,receipt=exchange(job['endpoint'],key);cache,nbytes=unpack(blob,panel['members']);del blob;attach=time.monotonic()-start;del ds,provider
    model_cfg=EntityModelConfig(history_steps=4,depth_input=False,current_rgb_only=True);policy=SmolVLAPolicy.from_pretrained(cfg['pretrained']);attach_entity_modules(policy,model_cfg);policy=policy.to('mps').eval();policy.model.vlm_with_expert.lm_expert.float();params={k:v for k,v in policy.named_parameters() if v.requires_grad};rec=read(a.source/'checkpoint_receipt.json');results=[]
    for tag in ('fallback','current'):
        ident=rec['retained'][tag];h=ident['sha256'];path=a.source/'verified_dense_states'/(h+'.pt');assert sha(path)==h;state=torch.load(path,map_location='cpu',weights_only=False);assert state['step']==ident['step'] and params.keys()==state['model'].keys()
        with torch.no_grad():
            for k,v in params.items():
                x=state['model'][k];assert x.shape==v.shape and x.dtype==v.dtype;v.copy_(x);assert torch.equal(v.detach().cpu(),x)
        del state;torch.mps.synchronize();t=time.monotonic();parts=[]
        with isolated_evaluation(policy,'mps'),torch.no_grad():
            for b,seed in cache:
                torch.manual_seed(seed);torch.mps.manual_seed(seed);loss,_,_=supervised_batch_losses(policy,b,model_cfg,'mps','blind',False,1.,cfg['action_coefficient'],cfg['box_coefficient'],cfg['offscreen_center_coefficient'],micro_batch_size=2);parts.append({k:float(v) for k,v in loss.items()})
            torch.mps.synchronize()
        results.append(dict(step=ident['step'],checkpoint_sha256=h,components={k:float(np.mean([v[k] for v in parts])) for k in parts[0]},rescore_seconds=time.monotonic()-t))
        write(out,dict(owner=job['pid'],consumer=os.getpid(),set_id=panel['id'],ram=receipt,tensor_bytes=nbytes,attach_including_identity_s=attach,results=results));print(results[-1],flush=True)
if __name__=='__main__':main()
