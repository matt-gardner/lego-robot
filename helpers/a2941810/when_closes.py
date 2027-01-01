import json, os, numpy as np
z=np.load(os.environ['LEGO_PLANNER']+'/results/r1-compare/plans-157-mix34.npz',allow_pickle=True); print({k:z[k].shape for k in z.files})
from pathlib import Path
import re
src=open('closing_check.py').read(); B=float(eval(re.search(r'^\s*BELOW\s*=\s*([^#\n]+)',src,re.M).group(1),{'np':np})) if re.search(r'^\s*BELOW\s*=',src,re.M) else np.radians(8)
print('closed below, rad',B)
def show(n,p):
    c=(p[:,:,5]<B); f=np.where(c.any(1),c.argmax(1),99)
    print(f'{n:7} already/at rows 0-14: {(f<15).mean():.0%} | 15-49: {((f>=15)&(f<99)).mean():.0%} | never {(f==99).mean():.0%} | middle row of those that close {np.median(f[f<99]):.0f}')
for k in z.files:
    if z[k].ndim==3 and z[k].shape[1:]==(50,6): show(k,z[k])
for m in ('mix3','mix4'):
    p=np.load(f'many-noise-{m}.npz')['plans']; show(m+'x8',p.reshape(-1,50,6))
