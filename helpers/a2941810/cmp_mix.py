import torch,glob
def rows(d,n=37):
    out=[]
    for k in range(n):
        o=torch.load(f'{d}/{k:04d}.pt',weights_only=False)['ordinary']
        out+=[hash(x.numpy().tobytes()) for x in o['actions']]
    return out
a,b=rows('mix-first'),rows('mix-windows'); print(len(a),len(set(a)),len(set(a)&set(b)))
from collections import Counter
for d in ('mix-first','mix-windows'):
    c=Counter(); r=Counter()
    for k in range(37):
        f=torch.load(f'{d}/{k:04d}.pt',weights_only=False); c.update(f['ordinary']['task']); r.update(f['corrections']['task'])
    print(d,dict(c),dict(r))
