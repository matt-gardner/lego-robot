import os,sys,json,time
sys.path[:0]=['.']
import rl_mix as m, numpy as np, torch
import so101.train_entity_sim as trainer
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.mask_head import attach_mask_head
if __name__=='__main__':
    R=m.ROOT/'outputs'
    torch.mps.set_per_process_memory_fraction(20e9/torch.mps.recommended_max_memory())
    policy,config,stats=load_entity_checkpoint(R/'turn-mix-7/training/averaged','mps'); policy.float().eval(); policy.model.box_to_base=.78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters(): p.requires_grad_(False)
    policy.model.rl_train_full_model=True
    attach_mask_head(policy,torch.load(R/'mix-dry/training/averaged/mask_head.pt',map_location='cpu',weights_only=True))
def main():
    mix=m.Mix(stats,2,live=2)
    try:
        for i in range(3):
            t0=time.time(); found=mix.turned(); print('waited',round(time.time()-t0,1),[(round(p,2),len(b['task']),'target_mask' in b) for p,b in found])
            for p,b in found:
                l=trainer.supervised_batch_losses(policy,b,config,'mps','blind',False,1.,1.,1.,.1,micro_batch_size=8,accumulate_gradients=True,loss_scale=.2,depth=(.02,.8,1.,1.) if 'target_mask' in b else (.02,.8))[0]
                print({k:round(float(v),4) for k,v in l.items()}, 'mask share', round(float(b['target_mask'].float().mean()),4) if 'target_mask' in b else None)
        print({k:float(v) for k,v in mix.tally.items()})
    finally: mix.close()
if __name__=='__main__': main()
