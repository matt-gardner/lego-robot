import sys; sys.path.insert(0,'.')
import fast_mix as f, torch, numpy as np
a,b,t=f.turn_rows(); print(len(a),len(b),{k:len(v) for k,v in t.items()})
for i,r in enumerate(a[0][0]+a[0][1]): r['number']=70000+i
st={'action_mean':np.zeros(6,np.float32),'action_std':np.ones(6,np.float32),'offset_std':np.ones((50,6),np.float32)}
try:
    s=f.default_collate([f.turn_sample(r,st) for r in a[0][0]+a[0][1]]); print({k:(tuple(v.shape),str(v.dtype)) if hasattr(v,'shape') else v for k,v in s.items()})
except Exception as e: print('sample',repr(e)[:300])
k=torch.tensor([0,63,64,4095,4096,35999]); c=f.colour(k); print(c.shape); x=c[:,0,:,0,0]*2-1; d=lambda j:(((x[:,j]+1)*127.5-2)/4).round().long(); print((d(2)*4096+d(0)*64+d(1)).tolist())
g=torch.load('mix-windows/0003.pt',weights_only=False); p=f.part_of(g['ordinary'],[1,5]); print(p['task'],[type(x) for x in p['roles']][:2],p['roles'], p['images'].shape)
