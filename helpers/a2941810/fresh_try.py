import os; os.environ['DRY']='1'
import json,torch,numpy as np,quick
from collections import Counter
from so101.trajectory_data import decode_actions
st=json.load(open(os.environ['LEGO_ROOT']+'/outputs/clean-corrections/training/averaged/metadata.json'))['normalization']
x=torch.load('fresh-5.pt',weights_only=False,mmap=True); L=np.array([np.asarray(a['sample']['history_action'])[-1]*np.asarray(st['action_std'])+np.asarray(st['action_mean']) for a in x])
P=np.stack([decode_actions(np.asarray(a['sample']['actions'],np.float32)[...,:6],l.astype(np.float32),st) for a,l in zip(x,L)])
d=quick.kind(*quick.Quick()(quick.radians(P),quick.radians(L)))
for t in('grasp','place','push'): print(t,dict(Counter(str(k) for k,a in zip(d,x) if a['sample']['task']==t)))
