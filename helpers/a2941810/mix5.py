import json, os
from collections import Counter
p=os.environ['LEGO_PLANNER']+'/other-commands/dagger-5/STARTS.json'; r=json.load(open(p)); k=lambda s:(s['command'],s['test_kind']); n=Counter(map(k,r)); c=Counter(); o=[]
for i,s in enumerate(r): o.append(((c[k(s)]+.5)/n[k(s)],i)); c[k(s)]+=1
r=[r[i] for _,i in sorted(o)]; json.dump(r,open(p,'w')); print(len(r), dict(Counter(map(k,r[:100]))))
