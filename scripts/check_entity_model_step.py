"""One original trainer update on its existing synthetic unit-test collection. Never a production artifact."""
import argparse,gc,json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from so101 import train_entity_sim as te
from so101.control_model.dense_tape import write
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.episode_storage import require_training_admission

p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('output',type=Path);a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'));from test_indexed_simulation_dataset import make_collection
captured={};ref={};real_step=torch.optim.AdamW.step; real_attach=te.attach_entity_modules; real_export=te.save_entity_checkpoint

def attach(model,cfg):
    obj=real_attach(model,cfg);ref['model']=model;return obj

def tick(opt,*args,**kwargs):
    model=ref['model'];watched={k:v for k,v in model.named_parameters() if k.endswith(('action_out_proj.weight','tracking_head.2.weight','history_motion_proj.weight','entity_numeric_proj.0.weight'))};assert len(watched)>=3;before={k:v.detach().clone() for k,v in watched.items()};grads={k:float(v.grad.abs().max()) if v.grad is not None else 0. for k,v in watched.items()}; val=real_step(opt,*args,**kwargs);torch.mps.synchronize();delta={k:float((v.detach()-before[k]).abs().max()) for k,v in watched.items()};assert all(x>0 for x in grads.values()) and all(x>0 for x in delta.values());captured.update(gradient_max_after_clip=grads,max_weight_delta=delta);return val

with tempfile.TemporaryDirectory() as td:
    td=Path(td);fixture=td/'synthetic';fixture.mkdir();paths,_=make_collection(fixture);require_training_admission(paths);run=td/'output';argv=['train_entity_sim','--collection',str(fixture),'--output',str(run),'--training-state',str(run/'training_state.pt'),'--pretrained',str(a.base),'--device','mps','--history-steps','4','--depth-mode','blind','--batch-size','2','--micro-batch-size','2','--no-paired-batches','--steps','1','--checkpoint-interval','1','--seed','61000'];
    with patch.object(sys,'argv',argv),patch.object(torch.optim.AdamW,'step',tick),patch.object(te,'attach_entity_modules',attach):te.main()
    model=ref.pop('model');log=json.loads((run/'sft_training.json').read_text());assert log['status']=='completed' and len(log['steps'])==1 and log['steps'][0]['step']==1;state=torch.load(run/'training_state.pt',map_location='cpu',weights_only=False);assert state['step']==1 and state['rng']['backend']=='mps' and all(v['step'].item()==1 for v in state['optimizer']['state'].values());pars=dict(model.named_parameters());assert set(state['model'])=={k for k,v in pars.items() if v.requires_grad};assert all(torch.equal(pars[k].detach().cpu(),v) for k,v in state['model'].items());nstate=len(state['optimizer']['state']);del state,pars;model.to('cpu');torch.mps.empty_cache();reloaded,cfg,norm=load_entity_checkpoint(run,'cpu',full_state=True);orig=model.state_dict();copies=reloaded.state_dict();assert orig.keys()==copies.keys() and all(torch.equal(v,copies[k]) and v.dtype==copies[k].dtype for k,v in orig.items());captured.update(checkpoint_tensors_verified=len(orig),checkpoint_trainable_and_frozen_exact=True,all_Adam_states_at_step_one=nstate,model=type(model.model).__name__,step=log['steps'][0],model_bytes=(run/'model.pt').stat().st_size,training_state_bytes=(run/'training_state.pt').stat().st_size)
captured.update(kind='synthetic_fixture_regression_original_train_entity_sim_not_dense_training',fixture='tests/test_indexed_simulation_dataset.py:make_collection',production_recordings_used=0,retained_weights=False);write(a.output,captured);print(json.dumps(captured),flush=True)
