import os,sys,pickle,glob
S='/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-seen'
sys.path[:0]=[S+'/src',S+'/scripts']
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(2)
size={'object':[], 'destination':[]}
from so101.control_model.simulation_dataset import ROLE_PROMPTS
for f in ('rest','sight','goal-far','goal-near','training','validation','mirror'):
    d=pickle.loads(Path(f'panels/{f}.pkl').read_bytes()); ss=d.samples if hasattr(d,'samples') else [r['sample'] for r in d['rows']]
    for s in ss:
        for e in range(int(s['entity_mask'].sum())):
            k='object' if s['roles'][e]==ROLE_PROMPTS['object'] else 'destination'
            size[k].append((float(s['entity_box'][e,2]),float(s['entity_visibility'][e]),f))
for k,v in size.items():
    a=np.array([(x,y) for x,y,_ in v]); 
    for vis in (0,1):
        b=a[a[:,1]==vis,0]
        if len(b): print(k,'in view' if vis else 'out of view',len(b),'size 10/50/90',np.percentile(b,[10,50,90]).round(3),'mean',b.mean().round(3))
from stage_rolling_continuation import use_seen_command
from so101.control_model.seen_command import Errors
state=torch.load(Path(os.environ['LEGO_ROOT'])/'outputs/depth-mask-image/training/training_state.pt',map_location='cpu',weights_only=False)
n=len(state['model']); use_seen_command(state,Errors())
w=state['model']; print('tensors',n,'->',len(w),'last',list(w)[-1],{k:tuple(w[k].shape) for k in ('model.entity_numeric_proj.0.weight','model.tracking_head.2.weight','model.no_box.weight')})
print('finite',all(torch.isfinite(w[k]).all() for k in w),'steps',{int(s['step']) for s in state['optimizer']['state'].values()})
c=w['model.entity_numeric_proj.0.weight']; print('column lengths x y z cx cy w h',c.norm(dim=0).tolist(),'no box',w['model.no_box.weight'].norm().item(),'bias',w['model.entity_numeric_proj.0.bias'].norm().item())
