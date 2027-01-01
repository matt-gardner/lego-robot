import json,numpy as np,os
from collections import defaultdict
import why_hovers as h
st={(r['name'],round(r['t'],1)):r for r in h.states()}
rows=[json.loads(l) for l in open('why-hovers.jsonl') if '"n2100,half,place,open"' in l]
D=np.degrees
for n in h.NAMES:
    d=[]
    for r in rows:
        if r['name']!=n: continue
        s=st[n,round(r['t'],1)]; plan=np.array(r['plan']); f=s['f']
        asked=s['asked']; k=np.round(np.arange(15)/30/.002).astype(int)
        k=k[k<len(asked)]
        d.append(np.abs(D(asked[k]-plan[:len(k)])).max(0))
    if d: print(n,'recorded order minus my plan, max deg per joint, median',np.median(d,0).round(1),'worst',np.max(d,0).round(1))
    own=[s for s in h.states() if s['name']==n]
    j=own[0]['joints']; told=own[0]['told']
    lag=np.abs(D(j[1:]-told[1:])); print('   |joint - applied| deg median',np.median(lag,0).round(2),'90%',np.percentile(lag,90,0).round(2),'| start joints',D(j[0]).round(0),'frames',len(j),'t0',own[0]['t'],'first',own[0]['f'])
